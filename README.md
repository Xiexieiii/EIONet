# Deep Error-Aware Iterative Optimization Network for Broadband Mosaiced Hyperspectral Imaging

[**Paper**](https://ieeexplore.ieee.org/document/11568947)

---

## Overview

This repository is the official project page for our paper **“Deep Error-Aware Iterative Optimization Network for Broadband Mosaiced Hyperspectral Imaging.”**

Snapshot hyperspectral imaging systems based on narrowband mosaic filter arrays often suffer from low signal-to-noise ratio, limited spectral coverage, and reduced spatial resolution. To alleviate these limitations, we investigate a new hyperspectral imaging paradigm that jointly uses:

- a **broadband mosaiced image**, which provides broadband spectral observations with improved light throughput; and
- a **high-resolution panchromatic image**, which provides detailed spatial structures of the same scene.

Based on these complementary observations, we propose **EIONet**, a deep error-aware iterative optimization network for reconstructing a high-spatial-resolution and high-spectral-quality hyperspectral image.

<!--
Add the teaser or system overview figure here.

<p align="center">
  <img src="assets/teaser.png" width="95%">
</p>
-->

## Method

### EIONet

We formulate hyperspectral reconstruction as a multi-stage iterative optimization process. Instead of producing the final result in a single feed-forward pass, EIONet progressively refines the current hyperspectral estimate and reduces the remaining reconstruction errors across iterations.

At each stage, the network exploits the complementary information from the broadband mosaiced observation and the high-resolution PAN image to update the hyperspectral image.

### Hierarchical Error-Aware Cube Updating Mechanism

A central component of EIONet is the **Hierarchical Error-Aware Cube Updating Mechanism (HECUM)**.

Different spatial-spectral regions have different reconstruction difficulties. Uniformly processing all regions can waste model capacity on easy areas while leaving challenging structures insufficiently restored. HECUM therefore:

- evaluates reconstruction difficulty during the iterative process;
- dynamically partitions spatial-spectral regions according to their difficulty;
- prioritizes feature enhancement in high-difficulty regions; and
- suppresses the accumulation and propagation of reconstruction errors across stages.

This error-aware updating strategy allows the network to focus on regions that require further correction, such as detailed textures, boundaries, and spectrally complex areas.

### Physics-Based Spectral Degradation Modeling

We further introduce a **Physics-Based Spectral Degradation Modeling** strategy.

The degradation from the target hyperspectral domain to the broadband observation domain is modeled using spectral response functions with explicit physical meaning. This design improves consistency between the reconstructed hyperspectral image and the actual imaging process, rather than relying solely on an unconstrained data-driven mapping.

<!--
Add the complete network architecture here.

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>

<p align="center">
  <em>Overall architecture of the proposed EIONet.</em>
</p>
-->

## Main Contributions

- We propose a novel hyperspectral imaging system that integrates a broadband mosaic image with a high-resolution panchromatic image of the same scene, establishing a new paradigm for high-resolution hyperspectral image acquisition.
- We introduce a Deep Error-Aware Iterative Optimization Network (EIONet), which iteratively reduces reconstruction errors to reconstruct images with both high spatial resolution and high spectral quality. Specifically, we design a Hierarchical Error-Aware Cube Updating Mechanism (HECUM) that dynamically partitions image regions based on their reconstruction difficulty during iterations. By prioritizing the enhancement of feature representation in high-difficulty areas, HECUM effectively suppresses the accumulation and propagation of errors.
- We employ a Physics-Based Spectral Degradation Modeling approach, constructing a spectral response function with well-defined physical meaning to accurately model the degradation process from the target domain to the observation domain.

## Contact

For further information about this work, please contact us:

**Phone:** +86 177 1664 6950

## Citation

If this work is useful for your research, please cite:

```bibtex
@article{Xie2026EIONet,
  author  = {Yunyu Xie and Nan Wang and Renwei Dian and Lishan Tan and Shutao Li},
  title   = {Deep Error-Aware Iterative Optimization Network for Broadband Mosaiced Hyperspectral Imaging},
  journal = {IEEE Transactions on Image Processing},
  volume  = {35},
  pages   = {6801--6814},
  year    = {2026},
  doi     = {10.1109/TIP.2026.3702371}
}
```

## Acknowledgements

We sincerely thank the researchers whose datasets and methods contribute to the evaluation of this work. Detailed acknowledgements will be updated together with the public release of the experimental resources.

