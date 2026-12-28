# SPDL

SPDL (Scalable and Performant Data Loading) is a library and project to
explore the design of performant data loading.

It provides flexible pipeline abstraction and a set of operations used
for processing array data.

SPDL does not depend on any ML framework. The pipeline package
(`spdl-core`) has no dependencies, and the I/O package (`spdl-io`) needs
only NumPy. The functions for PyTorch, JAX and Numba import those
libraries only when you call them.

![A conventional data loader runs the whole pipeline in each worker process, one sample at a time. An SPDL pipeline runs each stage with its own concurrency.](docs/source/_static/data/paradigm_shift.gif)

## Documentation

Please checkout [the documentation](https://facebookresearch.github.io/spdl).

## License

SPDL is BSD 2-Clause licensed, as found in the LICENSE file.

## Citation

Please use the following BibTex for citing our project if you find it useful.

```
@misc{hira2025scalableperformantdataloading,
   title={Scalable and Performant Data Loading},
   author={Moto Hira and Christian Puhrsch and Valentin Andrei and Roman Malinovskyy and Gael Le Lan and Abhinandan Krishnan and Joseph Cummings and Miguel Martin and Gokul Gunasekaran and Yuta Inoue and Alex J Turner and Raghuraman Krishnamoorthi},
   year={2025},
   eprint={2504.20067},
   archivePrefix={arXiv},
   primaryClass={cs.DC},
   url={https://arxiv.org/abs/2504.20067},
}
```
