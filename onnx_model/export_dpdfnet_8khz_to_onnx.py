from functools import partial

from .dpdfnet_8khz import DPDFNet8KHz
from .export_dpdfnet_to_onnx import main as export

main = partial(export, DPDFNet8KHz, "dpdfnet{}_8khz")


if __name__ == "__main__":
    main()
