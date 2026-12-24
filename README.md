# bluenoise

[![Stippled detail of a cactus wren singing beside a prickly pear blossom](docs/wren.png)](https://bluenoise.pages.dev/)

[Real-time stippling](https://bluenoise.pages.dev/) for images, video and webcam.

How should we place $N$ dots to represent a distribution of ink or light?

One answer comes from [optimal transport](https://www.geometry.caltech.edu/BlueNoise/). Given an image of density $\rho$ on $\Omega$, we seek a partition into cells $V_i$ of equal mass and a placement of dots $p_i$ that minimizes the cost of transporting each cell’s mass to its dot.

```math
\begin{gathered}
\min_{\{p_i,V_i\}} \; \sum_{i=1}^N \int_{V_i} \lVert x-p_i\rVert^2 \rho(x)\,dx \\[4pt]
\int_{V_i} \rho(x)\,dx = \frac{1}{N}\int_\Omega \rho(x)\,dx \quad \forall i
\end{gathered}
```

## References

[*Blue Noise through Optimal Transport*](https://www.geometry.caltech.edu/BlueNoise/)<br>
Fernando de Goes, Katherine Breeden, Victor Ostromoukhov and Mathieu Desbrun<br>
SIGGRAPH Asia 2012

### Related work

- [*Video Stippling*](https://arxiv.org/abs/1011.6049) — Thomas Houit and Frank Nielsen (2010)
- [*Weighted Linde–Buzo–Gray Stippling*](https://graphics.uni-konstanz.de/publikationen/Deussen2017LindeBuzoGray/index.html) — Oliver Deussen, Marc Spicker and Qian Zheng (2017)<br>
  [TouchDesigner implementation](https://dirt.design/portfolio/weighted-linde-buzo-gray-stippling/) — David Braun (2019)
- [*Linear-Time Transport with Rectified Flows*](https://perso.liris.cnrs.fr/david.coeurjolly/publication/rectflow-25/) — Khoa Do, David Coeurjolly, Pooran Memari and Nicolas Bonneel (2025)
- [*Shadercam*](https://github.com/tomjohndesign/shadercam) — Tom Johnson
