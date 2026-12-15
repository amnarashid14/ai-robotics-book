# Physical AI & Humanoid Robotics

[![Deploy to GitHub Pages](https://github.com/amnarashid14/ai-robotics-book/actions/workflows/deploy.yml/badge.svg)](https://github.com/amnarashid14/ai-robotics-book/actions/workflows/deploy.yml)

A 13-week, Docusaurus-powered textbook for students and engineers learning to design autonomous humanoid robot systems. The book combines ROS 2 middleware, Gazebo and Unity digital twins, NVIDIA Isaac AI tooling, and Vision-Language-Action (VLA) systems.

**Repository:** https://github.com/amnarashid14/ai-robotics-book
**Published book:** https://amnarashid14.github.io/ai-robotics-book/docs/intro

## What You Will Learn

- Design ROS 2 nodes, packages, topics, services, actions, and TF transform pipelines.
- Build and evaluate robot models and simulation worlds in Gazebo, URDF/SDF, and Unity.
- Use NVIDIA Isaac ROS and GPU-accelerated inference for perception and planning.
- Integrate vision, language, and action models with robotic control systems.
- Transfer validated behavior from simulation to physical humanoid platforms.
- Complete a capstone system that accepts voice commands and executes multi-step robotic tasks.

## Book Structure

| Section | Contents |
| --- | --- |
| Foundations | Physical AI concepts and robotics fundamentals |
| Module 1 | ROS 2 architecture, packages, nodes, communication, and transforms |
| Module 2 | Gazebo, URDF/SDF, Unity, and digital twin simulation |
| Module 3 | NVIDIA Isaac ROS, perception, planning, and GPU inference |
| Module 4 | VLA models, multimodal integration, and task planning |
| Capstone | Autonomous humanoid implementation and sim-to-real deployment |
| Appendices | Hardware, code samples, references, and citation guidance |

The curriculum is organized as:

- **Weeks 1-3:** The robotic nervous system (ROS 2)
- **Weeks 4-6:** Digital twin simulation
- **Weeks 7-9:** The AI-robot brain (NVIDIA Isaac)
- **Weeks 10-11:** Vision-Language-Action systems
- **Weeks 12-13:** Autonomous humanoid capstone

## Technology Stack

- [Docusaurus 3](https://docusaurus.io/) and React
- TypeScript
- ROS 2 Humble Hawksbill
- Gazebo Fortress
- NVIDIA Isaac ROS and Isaac Sim
- Unity 2022.3 LTS (optional)
- NVIDIA CUDA/TensorRT tooling (for accelerated workloads)
- GitHub Pages and GitHub Actions

## Reading the Book

Open the [published book](https://amnarashid14.github.io/ai-robotics-book/docs/intro) or start with [`docs/intro.md`](docs/intro.md).

The complete navigation is configured in [`sidebars.ts`](sidebars.ts).

## Local Development

### Prerequisites

- Node.js 20 or newer
- npm
- Git

For the robotics examples and full learning environment, the project documentation recommends:

- Ubuntu 22.04 LTS
- Python and C++ tooling
- ROS 2 Humble
- Gazebo Fortress
- 16 GB RAM minimum, 64 GB recommended
- An NVIDIA GPU with CUDA support; an RTX 3060 is the stated minimum

See [`docs/appendix/hardware.md`](docs/appendix/hardware.md) for hardware and setup guidance.

### Install and Run

```bash
git clone https://github.com/amnarashid14/ai-robotics-book.git
cd ai-robotics-book
npm ci
npm start
```

Docusaurus starts a local development server. Open the URL printed in the terminal, normally `http://localhost:3000/ai-robotics-book/`.

### Build

```bash
npm run build
```

The static site is generated in `build/`.

Preview the production build locally:

```bash
npm run serve
```

### Useful Commands

| Command | Purpose |
| --- | --- |
| `npm start` | Start the development server |
| `npm run build` | Create the production static site |
| `npm run serve` | Serve the generated `build/` directory |
| `npm run typecheck` | Run the TypeScript compiler |
| `npm run clear` | Clear Docusaurus caches |
| `npm run swizzle` | Customize Docusaurus theme components |

## Project Structure

```text
.
├── docs/                  # Book chapters and appendices
│   ├── foundations/
│   ├── module-1-ros/
│   ├── module-2-simulation/
│   ├── module-3-isaac/
│   ├── module-4-vla/
│   ├── capstone/
│   └── appendix/
├── src/
│   ├── pages/             # Docusaurus landing and support pages
│   ├── components/        # Reusable React components
│   └── css/               # Site-wide styles
├── static/                # Favicons, images, and public assets
├── specs/                 # Spec-Driven Development specifications
├── history/prompts/       # Prompt history records
├── docusaurus.config.ts   # Site title, URL, navbar, and theme settings
├── sidebars.ts            # Book navigation
└── package.json           # Dependencies and scripts
```

## Deployment

Deployment is automated with GitHub Actions. Pushing to `main` or manually dispatching the `Deploy to GitHub Pages` workflow builds the site and publishes `build/` to GitHub Pages.

The workflows are in [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) and [`.github/workflows/deployment.yml`](.github/workflows/deployment.yml).

## Contributing

1. Fork the repository.
2. Create a focused branch for your change.
3. Update or add Markdown/MDX content in `docs/`.
4. Run `npm run typecheck` and `npm run build`.
5. Open a pull request with a concise description and test/build results.

Contributions should follow the primary-source, reproducibility, APA citation, and quality requirements documented in [`.specify/memory/constitution.md`](.specify/memory/constitution.md).

## License

No license file is currently included in this repository. If you plan to reuse or redistribute the book or source code, confirm licensing terms with the repository owner before doing so.
