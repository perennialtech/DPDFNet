import os
import sys

from package.src.dpdfnet_native.banner import framed_logo


def print_banner(*, app="DPDFNet", powered_by="CEVA Inc.", version=None, use_unicode_box=True):
    if sys.stdout.isatty() and os.getenv("NO_BANNER", "").lower() not in {"1", "true", "yes"}:
        title = f"{app} v{version}" if version else app
        print(framed_logo(title, f"Powered by {powered_by}", use_unicode_box) + "\n", flush=True)
