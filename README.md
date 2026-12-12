# SteinerX

SteinerX aims to provide fast graph construction routines for use inside other algorithms. The first target is a portable Python solver for prize-collecting Steiner trees and forests that matches `pcst_fast` performance before exploring improvements and extensions.

See the [technical design](docs/design.md) for the implementation options and the parity benchmark plan.

## Attribution and license

The initial solver will follow the [fast Goemans–Williamson variant by Hegde, Indyk, and Schmidt](https://people.csail.mit.edu/ludwigs/papers/dimacs14_fastpcst.pdf). The upstream [`pcst_fast` project](https://github.com/fraenkel-lab/pcst_fast) is the reference implementation and benchmark baseline. Its [MIT license](https://github.com/fraenkel-lab/pcst_fast/blob/25ab31a245b2278848b5a8814924cdb3039b4279/LICENSE.txt) credits Ludwig Schmidt.

SteinerX is licensed under the [MIT License](LICENSE).
