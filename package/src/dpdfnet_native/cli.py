from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
import os
from pathlib import Path
import sys
import threading

from tqdm import tqdm
from .banner import print_banner
from .models import (
    DEFAULT_MODEL,
    available_model_entries,
    find_native_library,
    get_model_info,
    supported_models,
)


def _frame_progress(bar, lock):
    last = 0

    def update(done, total):
        nonlocal last
        if done == 0:
            with lock:
                bar.total += total
                bar.refresh()
        else:
            bar.update(done - last)
        last = done

    return update


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="dpdfnet-native", description="DPDFNet native CPU speech enhancement toolkit (48 kHz)."
    )
    try:
        version = metadata.version("dpdfnet-native")
    except metadata.PackageNotFoundError:
        version = "(local)"
    parser.add_argument("--version", action="version", version=f"%(prog)s {version}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("models", help="List the bundled models.")
    single = commands.add_parser("enhance", help="Enhance one audio file.")
    single.add_argument("input", type=Path, help="Input audio file.")
    single.add_argument("output", type=Path, help="Output WAV file.")
    batch = commands.add_parser(
        "enhance-dir", help="Enhance a directory of audio files (non-recursive)."
    )
    batch.add_argument("input_dir", type=Path, help="Directory containing audio files.")
    batch.add_argument("output_dir", type=Path, help="Output directory.")
    batch.add_argument("--workers", type=int, metavar="N", help="Parallel workers (default CPU count).")
    for command in (single, batch):
        command.add_argument(
            "--attn-limit-db",
            "--attn_limit_db",
            type=float,
            help="Attenuation limit in dB. Higher values allow stronger denoising.",
        )
        command.add_argument(
            "--model", default=DEFAULT_MODEL, choices=supported_models(), help="Model name to run."
        )
    return parser


def _print_model_table():
    rows = [("Model", "Sample rate", "Ready", "Description")]
    for model in available_model_entries():
        rows.append(
            (
                model["name"],
                f"{model['sample_rate'] // 1000} kHz",
                "yes" if model["ready"] else "no",
                model["description"],
            )
        )
    widths = [max(map(len, column)) for column in zip(*rows)]
    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(f"\n  Native library: {find_native_library() or 'not found'}\n")
    print(border)
    for i, row in enumerate(rows):
        print("| " + " | ".join(value.ljust(w) for value, w in zip(row, widths)) + " |")
        if i == 0:
            print(border)
    print(border, end="\n\n")
    return 0


def _run_enhance(args):
    from .api import enhance_file

    with tqdm(total=0, unit="frame", desc="Enhancing", dynamic_ncols=True) as bar:
        target = enhance_file(
            input_path=args.input,
            output_path=args.output,
            model=args.model,
            attn_limit_db=args.attn_limit_db,
            progress_callback=_frame_progress(bar, threading.Lock()),
        )
    print(f"Wrote enhanced audio: {target}")
    return 0


def _run_enhance_dir(args):
    from . import native_backend
    from .api import SUPPORTED_EXTENSIONS, _enhance_file_with_runner

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    audio_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not audio_files:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise FileNotFoundError(
            f"No supported audio files found in {input_dir}\nSupported extensions: {supported}"
        )

    workers = max(1, min(args.workers or os.cpu_count() or 1, len(audio_files)))
    output_dir.mkdir(parents=True, exist_ok=True)
    local = threading.local()
    runners = []
    lock = threading.Lock()
    errors = []

    # Parallel files already use multiple cores. Only a lone worker needs
    # the helper thread. Release all contexts after the executor joins.
    def process(path):
        if not hasattr(local, "runner"):
            local.runner = native_backend.NativeFrameRunner(args.model, single_thread=workers > 1)
            with lock:
                runners.append(local.runner)
        _enhance_file_with_runner(
            input_path=path,
            output_path=output_dir / f"{path.stem}_enhanced.wav",
            runner=local.runner,
            attn_limit_db=args.attn_limit_db,
            progress_callback=_frame_progress(frames, lock),
        )

    try:
        with (
            tqdm(total=len(audio_files), unit="file", desc="Files", dynamic_ncols=True) as files,
            tqdm(total=0, unit="frame", desc="Frames", dynamic_ncols=True) as frames,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = {pool.submit(process, path): path for path in audio_files}
            for future in as_completed(pending):
                path = pending[future]
                if (error := future.exception()) is not None:
                    errors.append(f"  {path}: {error}")
                files.update()
                files.set_postfix_str(path.name)
    finally:
        for runner in runners:
            runner.close()
    if errors:
        raise RuntimeError("Errors during processing:\n" + "\n".join(errors))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "models":
            return _print_model_table()
        info = get_model_info(args.model)
        print_banner(model_name=info.name, sample_rate=info.sample_rate, description=info.description)
        return _run_enhance(args) if args.command == "enhance" else _run_enhance_dir(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
