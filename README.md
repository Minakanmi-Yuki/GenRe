# GenRe project website

**Towards Generalist 6-DoF Grasp Quality Estimation via Equivariant Heterogeneous Graph Networks**

Open `index.html` in a modern browser with JavaScript enabled. The site works offline, including the point clouds, comparison charts and demo video. Links to external research resources require an internet connection.

## Publishing and maintenance

The directory is a static site with relative paths. For GitHub Pages, place its contents at the root of the publishing branch, keeping `.nojekyll` and the `assets/` directory. No package installation or build step is required. For a local HTTP preview, run `python3 -m http.server 8000 --bind 127.0.0.1` here and open [the local page](http://127.0.0.1:8000/).

[The GenRe project page](https://minakanmi-yuki.github.io/GenRe/) is served from the root of the `gh-pages` branch in [Minakanmi-Yuki/GenRe](https://github.com/Minakanmi-Yuki/GenRe). The canonical URL, social cover, four resource links and BibTeX entry are in [index.html](index.html).

## Teaser below the abstract

[ranking.js](ranking.js) renders Figure 1 from [assets/teaser.js](assets/teaser.js). Nine views share a point cloud sampled from the segmented RGB-D observation of GraspNet-1Billion RealSense scene 149, frame 224. Each column uses the same proposals for all three rankings. Original ranks them by the detector scores. Specialist (pretrained GraspGen) and Generalist (zero-shot GE-HGN) each combine their own normalized scores with the detector scores at a fixed fusion weight of α = 0.9. Each cell shows the top 12 after 3 cm and 30° non-maximum suppression. Gripper colors encode ground-truth outcomes. Both strong and marginal force closure count toward FC.

| Force closure in the top 12 | GraspNet | ZeroGrasp | GPG |
| --- | ---: | ---: | ---: |
| Original | 4 | 7 | 4 |
| Specialist | 3 | 3 | 3 |
| Generalist | 11 | 11 | 12 |

The five bars reproduce the paradigm comparison in Figure 1. They show mean AP on all 19 RealSense detectors at α = 0.9 across 90 test scenes. Original scores average 28.04 AP. Sampling-Eval averages 25.76 over six pretrained evaluators, Post-hoc averages 30.22 over five native GraRe checkpoints, Generalist (GE-HGN) reaches 41.70, and Oracle reaches 56.56. Changes use the published deltas before rounding. Focus, hover or tap for the exact scores. The separate five-detector zero-shot benchmark is in the Transfer section.

All 3D views rotate gently while visible. Drag or use the arrow keys to adjust the view, or press Home to reset it. Rotation resumes from the new angle after 2.4 seconds unless paused. The system setting for reduced motion starts the views paused. Each comparison shares a camera across its panes.

## Figures and experiments

The results follow the main text of the GenRe preprint. The real robot section also includes the physical failure breakdown from the appendix. All comparisons appear inline.

- [data.js](data.js) contains Tables 1–6, the series for the main experiments and the physical failure counts. [charts.js](charts.js) builds tables and plots in the browser. The paired percentages give RealSense and Kinect scores, except in the real robot table, where they give grasp success and scene completion.
- The benchmark table combines Table 1 with inference costs from Figure 8. Gains use the eight detectors in Table 2. The transfer table combines Table 4 with the changes over specialist training in Figure 4. Each camera has its own source pool sizes in Figure 5.
- [viewer.js](viewer.js) loads [assets/cases.js](assets/cases.js) as the reader approaches the three Figure 7 examples. The data come from RealSense scenes 101/128 (GraspGen), 148/132 (RGBMatters) and 177/128 (Contact-GraspNet), in scene/frame order. Each pair uses observed RGB-D points and post-NMS poses, re-scored with GE-HGN at α = 0.9. The force-closure counts change from 4, 5 and 1 to 12 each. Space toggles rotation on a focused comparison.
- [renderer.js](renderer.js) projects 3D points and gripper geometry to canvas. [chart-motion.js](chart-motion.js) animates plotted marks on first view and respects reduced motion. Only the method diagram uses an image from the paper. The social cover is for link previews.
- The Demo section embeds the 1080p GenRe-Demo-v6 web export (3:19) directly from `assets/media/Demo.mp4`. It loops inline with native controls, starts muted when visible and pauses offscreen. A manual pause is respected. Reduced-motion and data-saver modes leave playback to the viewer.

## Real robot failures

The six examples in Figure 11 use observations from the Franka Research 3 trials. [viewer.js](viewer.js) loads [assets/failures.js](assets/failures.js) as the section approaches the viewport. Each view shows a crop of the observed point cloud before the grasp. The red gripper illustrates the selected pose and predicted opening. The outcome comes from the trial record. Rotate each example independently by dragging or using the arrow keys. Space pauses or resumes rotation and Home resets the view.

The first four objects (cup, tin, star fruit and plush toy) illustrate four of the seven empty grasps. The corn slipped during lifting and the strawberry fell during transport. The table counts all 405 attempts across 81 trials, including the three empty grasps omitted from the six examples. Safety aborts count toward total failures.

## Credits

The project uses [GenRe-Datasets](https://huggingface.co/datasets/jibaoyuan/GenRe-Datasets) and observations from [GraspNet-1Billion](https://graspnet.net/). The font licenses for Inter, Newsreader and JetBrains Mono are in `assets/fonts/`. The GitHub and arXiv icons come from [Simple Icons](https://simpleicons.org/) under [CC0](LICENSE-simple-icons.md). The Hugging Face logo belongs to Hugging Face.
