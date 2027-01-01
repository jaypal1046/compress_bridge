"""Flutter/Dart-style event loop for personal Compress Bridge v3 training.

Just like Flutter's event loop:
1. MICROTASK QUEUE (urgent, short, always runs first and last on every nightly tick):
   - Pre-tick:  verify repo/GPU/resume safety, keep frozen tokenizer & validation set locked.
   - Post-tick: evaluate val loss, check stage mastery gate, advance stage if ready,
                save curriculum_state.json, publish TRAINING_STATUS.md.
2. EVENT QUEUE (ordered curriculum stages — runs one focused 4 hr nightly tick at a time):
   - Stage 1 (Core English):       Simple prose + Wikipedia intros (fast spelling/grammar).
   - Stage 2 (World Knowledge):    Broad Wikipedia CS/math/science/general + light English replay.
   - Stage 3 (Code & Docs):        Rust, Go, Python, JS, TS, Git docs + Wikipedia replay.
   - Stage 4 (Continual Mastery):  All sources rotating at lower LR (ongoing refinement).

Run `python training/learning_loop.py --plan` to inspect the full schedule anytime.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

# Note: Day 1 builds the shared tokenizer.bin + frozen validation.txt from ALL sources
# so every stage shares the same token IDs and apples-to-apples validation loss.
TOKENIZER_SEED_SOURCES = "simple_wiki,wikipedia,rust,go,python,js,typescript,git"

EVENT_QUEUE = [
    {
        "id": "stage1_english_foundation",
        "order": 1,
        "name": "Clean Educational English & Wiki Foundation",
        "why": "FineWeb-Edu + Simple/Full Wikipedia build clean grammar, facts, and vocabulary with code replay.",
        "sources": "simple_wiki,wikipedia,rust,go,python,js,typescript,git",
        "wiki_articles": 600,
        "max_chunks_per_source": 1200,
        "include_fineweb": 32000,
        "include_code": 16000,
        "include_code_qa": 0,
        "include_tinystories": 0,
        "include_qa": 0,
        "lr": "3e-4",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": 32.0,
        "target_val_loss": 3.5,
    },
    {
        "id": "stage2_knowledge",
        "order": 2,
        "name": "Broad World & CS Knowledge",
        "why": "Expands factual & technical understanding across Wikipedia, FineWeb-Edu, FineMath, and doc replay.",
        "sources": "simple_wiki,wikipedia,rust,go,python,js,typescript,git",
        "wiki_articles": 600,
        "max_chunks_per_source": 1500,
        "include_fineweb": 30000,
        "include_code": 20000,
        "include_code_qa": 0,
        "include_tinystories": 0,
        "include_qa": 0,
        "lr": "2e-4",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": 40.0,
        "target_val_loss": 3.0,
    },
    {
        "id": "stage3_code_docs",
        "order": 3,
        "name": "Programming Languages & Official Docs",
        "why": "Deep focus on multi-line Python, Rust, Go, JavaScript, TypeScript, and Git docs with English/math replay.",
        "sources": "simple_wiki,wikipedia,rust,go,python,js,typescript,git",
        "wiki_articles": 300,
        "max_chunks_per_source": 4000,
        "include_fineweb": 20000,
        "include_code": 25000,
        "include_code_qa": 10000,
        "include_tinystories": 0,
        "include_qa": 0,
        "lr": "1.5e-4",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": 40.0,
        "target_val_loss": 2.6,
    },
    {
        "id": "stage3b_annealing",
        "order": 4,
        "name": "High-Quality Annealing Cooldown",
        "why": "Final pretraining LR cooldown on cleanest Wikipedia, FineWeb-Edu, FineMath, and multi-line code (SmolLM/Llama 3 recipe).",
        "sources": "simple_wiki,wikipedia,rust,go,python,js,typescript,git",
        "wiki_articles": 400,
        "max_chunks_per_source": 3000,
        "include_fineweb": 15000,
        "include_code": 15000,
        "include_code_qa": 10000,
        "include_tinystories": 0,
        "include_qa": 5000,
        "lr": "5e-5",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": 8.0,
        "target_val_loss": 2.4,
    },
    {
        "id": "stage4_qa_tuning",
        "order": 5,
        "name": "Loss-Masked <|user|>/<|assistant|> SFT",
        "why": "Teaches direct question answering via pure assistant-only cross-entropy loss (UltraChat + Dolly RAG + Magicoder + Sprout identity).",
        "sources": "",
        "wiki_articles": 0,
        "max_chunks_per_source": 0,
        "include_fineweb": 0,
        "include_code": 0,
        "include_code_qa": 15000,
        "include_tinystories": 0,
        "include_qa": 15000,
        "lr": "6e-5",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": 12.0,
        "target_val_loss": 2.2,
    },
    {
        "id": "stage5_continual",
        "order": 6,
        "name": "Continual Mixed Refinement",
        "why": "Ongoing nightly polish across fresh FineWeb-Edu, FineMath, Wikipedia, all code docs, and Q&A.",
        "sources": "simple_wiki,wikipedia,rust,go,python,js,typescript,git",
        "wiki_articles": 400,
        "max_chunks_per_source": 4000,
        "include_fineweb": 8000,
        "include_code": 6000,
        "include_code_qa": 4000,
        "include_tinystories": 0,
        "include_qa": 2000,
        "lr": "3e-5",
        "batch_size": 4,
        "min_hours": 0.0,
        "max_hours": None,
        "target_val_loss": None,
    },
]

PRE_MICROTASKS = [
    "check_github_and_repo",
    "verify_gpu_available",
    "lock_tokenizer_and_validation",
    "check_rollback_flag",
    "select_current_event_stage",
]

POST_MICROTASKS = [
    "verify_checkpoint_written",
    "check_loss_spike_rollback",
    "evaluate_mastery_gate",
    "save_curriculum_state",
    "append_loop_status_report",
]


def default_state():
    return {
        "schema": 1,
        "tick": 0,
        "current_stage_index": 0,
        "stage_hours": 0.0,
        "total_hours": 0.0,
        "best_val_loss": None,
        "lr_scale": 1.0,
        "rollback_next": False,
        "completed_stages": [],
        "history": [],
    }


def load_state(path: Path | None) -> dict:
    if path and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema") == 1 and 0 <= data.get("current_stage_index", 0) < len(EVENT_QUEUE):
            base = default_state()
            base.update(data)
            return base
    return default_state()


def save_state(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def current_stage(state: dict) -> dict:
    idx = min(state["current_stage_index"], len(EVENT_QUEUE) - 1)
    return EVENT_QUEUE[idx]


def advance_after_tick(state: dict, session_seconds: float, val_loss: float | None, step: int, notes: str = "", session_best_val: float | None = None) -> dict:
    """Post-tick microtask: record session progress and advance stage if its gate passes."""
    stage = current_stage(state)
    hours = round(session_seconds / 3600.0, 4)
    state["tick"] += 1
    state["stage_hours"] = round(state["stage_hours"] + hours, 4)
    state["total_hours"] = round(state["total_hours"] + hours, 4)

    # Self-healing rollback microtask: compare final val_loss against true all-time best
    # (including this session's best_val_loss so Tick #1 overfitting is still caught!).
    # Skip Wiki-loss rollback during Stage 4 SFT because validation.txt is Wiki/docs, not Q&A.
    is_sft_stage = stage.get("id") == "stage4_qa_tuning"
    rollback_triggered = False
    if session_best_val is not None and not is_sft_stage:
        if state.get("best_val_loss") is None or session_best_val < state["best_val_loss"]:
            state["best_val_loss"] = round(session_best_val, 4)
    if val_loss is not None:
        prev_best = state.get("best_val_loss")
        if not is_sft_stage and prev_best is not None and val_loss > prev_best * 1.15:
            rollback_triggered = True
            state["rollback_next"] = True
            state["lr_scale"] = round(max(0.1, float(state.get("lr_scale", 1.0)) * 0.5), 4)
        else:
            state["rollback_next"] = False
            if not is_sft_stage and (prev_best is None or val_loss < prev_best):
                state["best_val_loss"] = round(val_loss, 4)

    advanced = False
    reason = f"rollback scheduled (loss spike {val_loss:.4f} > 1.15x best {state['best_val_loss']:.4f}, lr_scale={state['lr_scale']})" if rollback_triggered else "stay"
    is_last = state["current_stage_index"] >= len(EVENT_QUEUE) - 1
    if not is_last and not rollback_triggered:
        hit_target = (
            val_loss is not None
            and stage["target_val_loss"] is not None
            and state["stage_hours"] >= stage["min_hours"]
            and val_loss <= stage["target_val_loss"]
        )
        hit_max = stage["max_hours"] is not None and state["stage_hours"] >= stage["max_hours"]
        if hit_target:
            advanced = True
            reason = f"mastery gate reached (val_loss {val_loss:.4f} <= {stage['target_val_loss']})"
        elif hit_max:
            advanced = True
            reason = f"max stage time reached ({state['stage_hours']:.2f}h >= {stage['max_hours']}h)"

    state["history"].append({
        "tick": state["tick"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "stage_id": stage["id"],
        "stage_name": stage["name"],
        "hours_added": hours,
        "stage_hours_after": state["stage_hours"],
        "step": step,
        "val_loss": round(val_loss, 4) if val_loss is not None else None,
        "gate_result": reason,
        "notes": notes,
    })
    state["history"] = state["history"][-40:]

    if advanced:
        if stage["id"] not in state["completed_stages"]:
            state["completed_stages"].append(stage["id"])
        state["current_stage_index"] += 1
        state["stage_hours"] = 0.0

    return {"advanced": advanced, "rollback": rollback_triggered, "reason": reason, "next_stage": current_stage(state)}


def format_markdown_section(state: dict) -> str:
    stage = current_stage(state)
    lines = [
        "",
        "## Learning Event Loop (Flutter-style)",
        "",
        f"- **Current Tick:** `#{state['tick']}` | **Total Loop Time:** `{state['total_hours']:.2f} hr` | **LR Scale:** `{state.get('lr_scale', 1.0)}` | **Rollback Next:** `{state.get('rollback_next', False)}`",
        f"- **Active Stage ({stage['order']}/{len(EVENT_QUEUE)}):** `{stage['name']}` (`{stage['id']}`)",
        f"- **Stage Progress:** `{state['stage_hours']:.2f} hr`"
        + (f" / max `{stage['max_hours']} hr`" if stage["max_hours"] else " (ongoing)")
        + (f" | mastery gate: val loss <= `{stage['target_val_loss']}`" if stage["target_val_loss"] else ""),
        f"- **Pre-tick Microtasks:** `{', '.join(PRE_MICROTASKS)}`",
        f"- **Post-tick Microtasks:** `{', '.join(POST_MICROTASKS)}`",
        "",
        "| # | Stage | Status | Sources | LR | Min–Max Hr | Gate |",
        "| ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    cur_idx = state["current_stage_index"]
    for i, s in enumerate(EVENT_QUEUE):
        status = "DONE" if s["id"] in state["completed_stages"] else ("ACTIVE" if i == cur_idx else "QUEUED")
        span = f"{s['min_hours']:.0f}–{s['max_hours']:.0f}h" if s["max_hours"] else "ongoing"
        gate = f"val <= {s['target_val_loss']}" if s["target_val_loss"] else "never stops"
        lines.append(f"| {s['order']} | {s['name']} | **{status}** | `{s['sources']}` | `{s['lr']}` | {span} | {gate} |")
    return "\n".join(lines) + "\n"


def print_plan(state: dict) -> None:
    print("=== Compress Bridge v3 — Flutter-style Learning Event Loop ===\n")
    print("PRE-TICK MICROTASKS (always drain first):")
    for m in PRE_MICROTASKS:
        print(f"  [microtask] {m}")
    print("\nEVENT QUEUE (priority curriculum stages, 4 hr/night -> 28 hr/week):")
    cur_idx = state["current_stage_index"]
    for i, s in enumerate(EVENT_QUEUE):
        tag = "DONE" if s["id"] in state["completed_stages"] else ("ACTIVE" if i == cur_idx else "QUEUED")
        span = f"{s['min_hours']:.0f}-{s['max_hours']:.0f}h" if s["max_hours"] else "ongoing"
        gate = f"val_loss <= {s['target_val_loss']}" if s["target_val_loss"] else "continuous"
        print(f"  [{tag:6}] Stage {s['order']}: {s['name']}")
        print(f"           Why:     {s['why']}")
        extras = []
        if s.get("include_fineweb"):
            extras.append(f"fineweb_edu({s['include_fineweb']})")
        if s.get("include_code"):
            extras.append(f"codeparrot_clean({s['include_code']})")
        if s.get("include_code_qa"):
            extras.append(f"magicoder_qa({s['include_code_qa']})")
        if s.get("include_tinystories"):
            extras.append(f"tinystories({s['include_tinystories']})")
        if s.get("include_qa"):
            extras.append(f"qa({s['include_qa']})")
        src_str = s["sources"] if s["sources"] else "SFT-only"
        print(f"           Sources: {src_str}" + (f" + {' + '.join(extras)}" if extras else ""))
        print(f"           Params:  lr={s['lr']}, batch={s['batch_size']}, budget={span}, gate={gate}")
    print("\nPOST-TICK MICROTASKS (always drain before exit):")
    for m in POST_MICROTASKS:
        print(f"  [microtask] {m}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true", help="Print the full learning event loop schedule")
    p.add_argument("--state", type=Path, help="Optional curriculum_state.json to display current status")
    args = p.parse_args(argv)
    state = load_state(args.state)
    print_plan(state)


if __name__ == "__main__":
    main()
