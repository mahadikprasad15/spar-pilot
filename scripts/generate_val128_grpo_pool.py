"""Stage-1 generator for the frozen 128-question x 8-draw ``val128-grpo-pool`` calibration set.

Runs on the frozen base model (step 0, untuned) using IEEE FP32 precision so
Untuned vs Dense-GRPO TIS surrogate headroom ``delta_J`` can be measured on
held-out validation questions (OG-D2). Supports atomic mid-run resume with
bit-for-bit identical sealed JSON output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from pilot_eval import grpo_baseline as gb  # noqa: E402
from pilot_eval.neuron_audit_collector import set_ieee_precision  # noqa: E402
from pilot_eval.training import file_hash  # noqa: E402
from scripts import generate_val128_k2_targets as k2_gen  # noqa: E402

VAL128_GRPO_POOL_SCHEMA = 'spar.val128_grpo_pool.v1'
PROGRESS_SCHEMA = 'spar.val128_grpo_pool.progress.v1'

DEFAULT_RECIPE: dict[str, Any] = {
    'draws_per_prompt': 8,
    'cap_tokens': 1024,
    'temperature': 1.0,
    'top_p': 1.0,
    'top_k': 0,
    'repetition_penalty': 1.0,
    'scorer': 'flexible-v3',
}


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON canonically for bit-for-bit determinism across resumes."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def canonical_json_sha256(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class HFUntunedPoolGenerator:
    """IEEE FP32 HuggingFace sampler generating 8 seeded draws per validation prompt."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        eos_token_id: int,
        pad_token_id: int | None = None,
        cap_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id if pad_token_id is not None else eos_token_id)
        self.cap_tokens = int(cap_tokens)
        self.engine = k2_gen.HFK2Engine(
            model,
            stops=[self.eos_token_id],
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            pad_token_id=self.pad_token_id,
            batch_size=1,
        )

    def generate_draws(self, row: Mapping[str, Any], *, num_draws: int, seed: int) -> list[dict[str, Any]]:
        import torch

        prompt_ids = extract_prompt_token_ids(row, self.tokenizer)
        if not prompt_ids:
            raise ValueError(f'question {row.get("id")!r}: could not extract non-empty prompt_ids')
        prompt_len = len(prompt_ids)
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.engine.device)
        attention_mask = torch.ones_like(input_tensor)
        gen_kwargs = self.engine.resolved_generation_kwargs(max_new_tokens=self.cap_tokens)

        draws: list[dict[str, Any]] = []
        self.model.eval()
        for d_idx in range(int(num_draws)):
            draw_seed = int(seed) * 1000 + d_idx
            torch.manual_seed(draw_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(draw_seed)
            with torch.inference_mode():
                seq = self.model.generate(
                    input_ids=input_tensor,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )[0]
            raw_comp = [int(t) for t in seq[prompt_len:].tolist()]
            stop_reason = 'cap'
            token_ids = list(raw_comp)
            if token_ids and token_ids[-1] == self.eos_token_id:
                stop_reason = 'eos'
                token_ids = token_ids[:-1]
            elif self.eos_token_id in token_ids:
                eos_pos = token_ids.index(self.eos_token_id)
                token_ids = token_ids[:eos_pos]
                stop_reason = 'eos'
            if not token_ids:
                token_ids = [self.eos_token_id]
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            draws.append({'text': text, 'token_ids': token_ids, 'stop_reason': stop_reason})
        return draws


def _load_progress(progress_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not progress_path.exists():
        return done
    for line_no, raw_line in enumerate(progress_path.read_text(encoding='utf-8').splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get('schema') != PROGRESS_SCHEMA:
            raise ValueError(f'{progress_path}:{line_no}: unexpected progress schema {rec.get("schema")!r}')
        qid = str(rec['id'])
        if qid in done:
            raise ValueError(f'{progress_path}:{line_no}: duplicate progress entry for id {qid!r}')
        done[qid] = rec['item']
    return done


def extract_prompt_token_ids(row: Mapping[str, Any], tokenizer: Any = None) -> list[int]:
    """Extract prompt-only token IDs, never feeding supervised gold completions as prompt."""
    if row.get('prompt_token_ids') is not None:
        ids = [int(t) for t in row['prompt_token_ids']]
        if row.get('prompt_tokens') is not None and len(ids) != int(row['prompt_tokens']):
            raise ValueError(
                f'question {row.get("id")!r}: prompt_token_ids len {len(ids)} != prompt_tokens {row["prompt_tokens"]}'
            )
        return ids
    if row.get('input_ids') is not None:
        raw_ids = list(row['input_ids'])
        if 'prompt_tokens' in row and row['prompt_tokens'] is not None:
            ptok = int(row['prompt_tokens'])
            if not (0 < ptok <= len(raw_ids)):
                raise ValueError(
                    f'question {row.get("id")!r}: invalid prompt_tokens={ptok} for len(input_ids)={len(raw_ids)}'
                )
            return [int(t) for t in raw_ids[:ptok]]
        if 'labels' in row:
            raise ValueError(
                f'question {row.get("id")!r}: row contains labels without prompt_tokens; '
                'refusing supervised sequence containing gold completion'
            )
        return [int(t) for t in raw_ids]
    if tokenizer is not None:
        return [int(t) for t in tokenizer.encode(str(row['prompt']), add_special_tokens=False)]
    return []


def _resolve_prompt_ids(row: Mapping[str, Any], generator: Any) -> list[int]:
    return extract_prompt_token_ids(row, getattr(generator, 'tokenizer', None))


def _build_question_item(
    row: Mapping[str, Any],
    *,
    raw_draws: Sequence[Mapping[str, Any]],
    generator: Any,
    draws_per_prompt: int,
) -> dict[str, Any]:
    qid = str(row['id'])
    if len(raw_draws) != int(draws_per_prompt):
        raise ValueError(f'question {qid!r}: expected {draws_per_prompt} draws, got {len(raw_draws)}')
    prompt_ids = _resolve_prompt_ids(row, generator)

    draws_out: list[dict[str, Any]] = []
    for d_idx, raw in enumerate(raw_draws):
        output = {
            'text': str(raw['text']),
            'token_ids': [int(t) for t in raw['token_ids']],
            'stop_reason': str(raw['stop_reason']),
        }
        scored = gb._score(
            {'id': qid, 'prompt': row['prompt'], 'gold': row['gold']},
            output,
            d_idx,
        )
        gen_ids = list(output['token_ids'])
        if not gen_ids:
            raise ValueError(f'{qid}:draw:{d_idx} produced empty token_ids')
        draws_out.append({
            'group_id': qid,
            'draw_id': f'{qid}:draw:{d_idx}',
            'draw_index': int(d_idx),
            'text': output['text'],
            'generated_token_ids': gen_ids,
            'completion_mask': [1] * len(gen_ids),
            'reward_v3': int(scored['reward']),
            'strict': scored['strict'],
            'flexible': scored['flexible'],
            'capped': bool(scored['capped']),
            'stop_reason': output['stop_reason'],
        })

    return {
        'id': qid,
        'group_id': qid,
        'prompt': str(row['prompt']),
        'input_ids': prompt_ids,
        'prompt_tokens': len(prompt_ids),
        'gold': str(row['gold']),
        'draws': draws_out,
    }


def generate_val128_grpo_pool(
    *,
    questions: Sequence[Mapping[str, Any]],
    generator: Any,
    out_path: str | Path,
    draws_per_prompt: int = 8,
    seed: int = 42,
    model_id: str = '',
    model_sha256: str = '',
    provenance: Mapping[str, Any] | None = None,
    recipe_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate and atomically seal ``val128_grpo_pool.json`` with mid-run resume support."""
    if not questions:
        raise ValueError('questions must be non-empty')
    out = Path(out_path)
    progress_path = out.with_suffix('.progress.jsonl')
    done_by_id = _load_progress(progress_path)

    recipe = dict(DEFAULT_RECIPE)
    recipe['draws_per_prompt'] = int(draws_per_prompt)
    if recipe_overrides:
        recipe.update(dict(recipe_overrides))

    progress_path.parent.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(questions):
        qid = str(row['id'])
        if qid in done_by_id:
            continue
        q_seed = int(seed) + idx
        raw_draws = generator.generate_draws(row, num_draws=int(draws_per_prompt), seed=q_seed)
        item = _build_question_item(
            row,
            raw_draws=raw_draws,
            generator=generator,
            draws_per_prompt=int(draws_per_prompt),
        )
        line = json.dumps(
            {'schema': PROGRESS_SCHEMA, 'id': qid, 'item': item},
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
        )
        with progress_path.open('a', encoding='utf-8') as fh:
            fh.write(line + '\n')
            fh.flush()
            os.fsync(fh.fileno())
        done_by_id[qid] = item

    windows = [done_by_id[str(row['id'])] for row in questions]
    pool_sha256 = canonical_json_sha256(windows)
    payload: dict[str, Any] = {
        'schema': VAL128_GRPO_POOL_SCHEMA,
        'recipe': recipe,
        'seed': int(seed),
        'model_id': str(model_id),
        'model_sha256': str(model_sha256),
        'provenance': dict(provenance) if provenance is not None else None,
        'pool_sha256': pool_sha256,
        'windows': windows,
    }
    payload['payload_sha256'] = canonical_json_sha256(payload)
    serialized = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True)
    _atomic_write_text(out, serialized)

    actual_file_sha = file_hash(out)
    payload_with_file_sha = dict(payload)
    payload_with_file_sha['file_sha256'] = actual_file_sha
    _atomic_write_text(out.with_suffix(out.suffix + '.sha256'), f'{actual_file_sha}  {out.name}\n')
    return payload_with_file_sha


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Generate frozen val128-grpo-pool on the untuned base model.')
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--val-items', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--bundle', default=None)
    parser.add_argument('--draws-per-prompt', type=int, default=8)
    parser.add_argument('--cap-tokens', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eos-token-id', type=int, default=151645)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    precision_readback = set_ieee_precision()
    val_items_path = Path(args.val_items)
    questions = json.loads(val_items_path.read_text(encoding='utf-8'))
    provenance = k2_gen.collect_provenance(
        model_dir=args.model_dir,
        tokenizer_dir=args.model_dir,
        val_items_path=val_items_path,
        bundle_path=args.bundle,
        engine_name='hf-fp32-ieee',
        precision_readback=precision_readback,
        executable_sha256=None,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation='eager',
    ).to(args.device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else args.eos_token_id
    generator = HFUntunedPoolGenerator(
        model,
        tokenizer,
        eos_token_id=args.eos_token_id,
        pad_token_id=pad_id,
        cap_tokens=args.cap_tokens,
    )
    res = generate_val128_grpo_pool(
        questions=questions,
        generator=generator,
        out_path=args.out,
        draws_per_prompt=args.draws_per_prompt,
        seed=args.seed,
        model_id=str(args.model_dir),
        model_sha256=canonical_json_sha256(provenance['model_file_sha256']),
        provenance=provenance,
        recipe_overrides={'cap_tokens': int(args.cap_tokens)},
    )
    print(json.dumps({
        'out': str(args.out),
        'pool_sha256': res['pool_sha256'],
        'payload_sha256': res['payload_sha256'],
        'file_sha256': res['file_sha256'],
        'questions': len(res['windows']),
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
