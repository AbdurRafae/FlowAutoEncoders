from setuptools import setup, find_packages

setup(
    name='FAE',
    description='Flow AutoEncoders',
    version='1.0',
    packages=find_packages(exclude=['tests']),
    install_requires=[
        "torch",
        "numpy"
    ],
    license='MIT',
    author='....',
    author_email='....',
    url='....'
)
