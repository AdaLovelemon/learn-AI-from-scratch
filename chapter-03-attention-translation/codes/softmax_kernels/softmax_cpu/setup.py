from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='softmax_cpu',
    ext_modules=[
        CppExtension(
            name='softmax_cpu', # 编译出的模块名
            sources=['softmax_cpu.cpp'],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
