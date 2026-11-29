# Court study annotation records

The 100 training images are intentionally omitted from this runtime submission
at the owner's request. They are preserved in the external cleanup backup under
`removed/court_module/dataset/images/`.

`annotations.json` retains the original point coordinates, visibility and
provenance; it does not contain image pixels. It has 100 training records,
90 currently complete/usable by label status and ten needing review. There is
no held-out set. `consolidation.json` preserves consolidation provenance.

The website does not read these labels. Restore the images before using the
study's training or labelling commands. See [the study README](../README.md).
