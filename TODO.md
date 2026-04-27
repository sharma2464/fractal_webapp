# TODO

## Optimization

- Skip `encode_volume` while the app is in `2D` mode, because the 3D texture is not visible.
- Add adaptive 3D ray-march quality: fewer samples for shorter rays, more samples for deep volume paths.
- Upload only dirty uniform buffers instead of writing all uniforms every frame.
- Spread Z-volume baking across animation frames so the UI stays responsive during builds.
- Add an automatic quality mode that lowers simulation or volume resolution when frame time is high.
- Cache bind group views and avoid recreating GPU resources unless resolution or texture shape changes.
- Profile shader cost for `Shape`, `Clean`, and invert modes during deeper performance tuning.

## Rendering / Analysis Features

- Add chaos metric modes for flip-time detection and Lyapunov-style divergence.
- Add a 1D transfer-function editor for color and opacity instead of only procedural sliders.
- Add timeline controls for pause, scrub, and playback speed through the Z history.
- Add slice-plane rendering with visible X/Y/Z planes and draggable cut handles.
- Add visual presets such as MRI, Mono Scan, Wave Shell, Motion Core, and Gap Isolate.
- Add camera bookmarks for saving and restoring useful 3D viewpoints.
- Add WebM/GIF recording in addition to PNG export. Skipped for now because recording is not required.
- Add a data inspector that shows the sampled state vector under the cursor.
- Add expanded shape formulas: Energy, Curl, Interference, Orbit Trap, Fold, Ridge, and Chaos Edge.
- Add coordinate warps: Polar, Spiral, Twist, and State Warp.
- Add iso-surface emphasis for thin shells, tunnels, and membranes.
- Add formula mixing so two shape formulas can blend into new structures.
- Add creative system variants: driven, damped, coupled-field, and multi-layer chaos dynamics. (implemented)
- Add deterministic randomness controls for seed, random amount, and symmetry breaking. (implemented)
- Add true configurable N-link pendulums after the creative system variants.

## UX Polish

- Keep refining mode-specific controls so 2D and 3D views only show relevant settings.
- Add reset buttons per panel for Input, Output, Style, and Crop.
- Add inline descriptions or a compact help popover for advanced controls.
- Persist UI settings in `localStorage` so reloads keep the current setup.
- Add a first-run preset that makes the 3D volume immediately visible without waiting for history to fill.