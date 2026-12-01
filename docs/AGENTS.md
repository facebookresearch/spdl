# SPDL documentation

## Where new pages go

- **Optimization Workflow** (`source/optimization_guide/`): the overall
  workflow of pipeline optimization, such as checking whether data loading is
  the bottleneck, reading the performance statistics and resolving the
  bottleneck, and the measurement pages that are part of it, such as monitoring
  a loader's resource use. Do not add pages about individual optimization
  techniques here.
- **Optimization Techniques** (`source/optimization_techniques/`): one page
  per technique, explaining when it helps, how to use it and what it costs.
  Group related techniques in a subdirectory with its own `index.rst`.
- **Case Studies** (`source/case_studies/`): investigations of specific
  pipelines, explaining what was measured, what was tried and what was
  learned.
- **Knowledge Base** (`source/knowledge_base/`): generated from
  `tools/skills/`. Edit the Markdown there, not the generated pages.
- **Getting Started** (`source/getting_started/`): building pipelines,
  execution models and design practices.

## Moving or removing a page

Add a redirect from the old HTML path to the new one in
`scripts/spdl_docs_redirects.py`, and update the links that point to it.
