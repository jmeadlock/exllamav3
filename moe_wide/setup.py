import importlib.util, os
from setuptools import setup
from torch.utils import cpp_extension as c
s = importlib.util.spec_from_file_location("cuda_flags", "../exllamav3/util/cuda_flags.py"); f = importlib.util.module_from_spec(s); s.loader.exec_module(f)
setup(name="exl3_moe_wide_ext", ext_modules=[c.CUDAExtension("exl3_moe_wide_ext", ["wide_bind.cpp", "exl3_moe_wide.cu", "devctx.cu"],
      extra_compile_args={"cxx": ["-O3"], "nvcc": f.cuda_cflags(cuda_home=c.CUDA_HOME, debug=False, hip=False) + ["-Xptxas", "-v", "-DWIDE_STAGES=" + os.environ.get("WIDE_STAGES", "3")]})], cmdclass={"build_ext": c.BuildExtension})
