from functools import partial

from .dpdfnet_48khz_hr import DPDFNet48HR
from .export_dpdfnet_to_onnx import main as export

main = partial(export, DPDFNet48HR, "dpdfnet{}_48khz_hr")


if __name__ == "__main__":
    main()
