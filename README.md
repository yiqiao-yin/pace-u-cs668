# CS668 Analytics Capstone Project

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![Course Level](https://img.shields.io/badge/level-graduate-orange.svg)
![Pace University](https://img.shields.io/badge/institution-Pace%20University-purple.svg)
![Data Science](https://img.shields.io/badge/field-data%20science-green.svg)
![PyTorch](https://img.shields.io/badge/framework-PyTorch-red.svg)
![Gradio](https://img.shields.io/badge/platform-Gradio-yellow.svg)
![Streamlit](https://img.shields.io/badge/platform-Streamlit-red.svg)
![LaTeX](https://img.shields.io/badge/docs-LaTeX%2FOverleaf-blue.svg)
![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)

📖 **Course site: [yiqiao-yin.github.io/pace-u-cs668](https://yiqiao-yin.github.io/pace-u-cs668/)** — every module below, rendered as a book with search, LaTeX math, and per-module navigation.

🗓️ **[Deadlines](DEADLINES.md)** — every deliverable for the semester, in one file.

🤖 **[Getting Started with AI Tools](GETTING_STARTED_AI_TOOLS.md)** — new to Claude Code? Start here.

## Table of Contents
- [Deadlines](DEADLINES.md)
- [Getting Started with AI Tools](GETTING_STARTED_AI_TOOLS.md)
- [Syllabus](#syllabus)
- [Course Topics](#course-topics)
  - [Schedule and Learning Goals](#schedule-and-learning-goals)
  - [Module 01: Data Science Essentials](#module-01-data-science-essentials)
  - [Module 02: PyTorch Basics](#module-02-pytorch-basics)
  - [Module 03: DeepSpeed Basics](#module-03-deepspeed-basics)
  - [Module 04: Gradio Apps](#module-04-gradio-apps)
  - [Module 05: Streamlit Apps](#module-05-streamlit-apps)
  - [Module 06: LLM Fundamentals](#module-06-llm-fundamentals)
  - [Module 07: Prompt Engineering](#module-07-prompt-engineering)
  - [Module 08: RAG Systems](#module-08-rag-systems)
  - [Module 09: Fine-Tuning](#module-09-fine-tuning)
  - [Module 10: AI Agents](#module-10-ai-agents)
- [The Capstone Project](#the-capstone-project)
  - [Two Tracks](#two-tracks)
  - [Poster and Paper Requirements](#poster-and-paper-requirements)
- [Docs](#docs)
  - [Folder Structure](#folder-structure)
  - [Building the site locally](#building-the-site-locally)

## Syllabus

### Course Description
The purpose of the Analytics Capstone Project is for students to apply the knowledge and skills acquired during their master's program to a project involving actual data in a real world setting. During the project, students will apply the entire data science process from identifying a problem or opportunity, and collecting and processing actual data, to applying suitable and appropriate analytic methods to find a solution.

Both the problem statement for the project and the datasets will come from real-world domains similar to those that students might typically encounter within industry, government, or academic research. The course will culminate with each student making a presentation of his or her work, and submitting a final paper, and, if applicable, a computer application.

**This course requires a great deal of self-directed work and the ability to manage time and meet deadlines.**

[Back to TOC](#table-of-contents)

### Main Tools
- **[Claude Code](GETTING_STARTED_AI_TOOLS.md)** — the primary tool for this course. Used for writing, reading, and debugging the code behind your project.
- **[Overleaf](https://www.overleaf.com/)** — collaborative LaTeX, for the paper and the poster.
- **PyTorch**, **Gradio**, **Streamlit** — covered in modules 02–05, for the App track.

**Note**: For all links in all course documents, if you are accessing this page from the iOS app, hold the link and open it in a new tab. That is much easier to navigate.

### Prerequisites/Corequisites
**Prerequisites:** CS 666, minimum grade of C. Open to Data Science Majors.

**Credits:** 3.

**Delivery:** Online. Email response time is 24–48 hours.

### Course Learning Objectives
Successful students will:
1. Gain research skills, and learn the different components of the Analytics Capstone project.
2. Understand the deliverables required, with respect to the timeline.
3. Take a problem statement of their own choosing and provide a novel approach toward developing a solution.
4. Run experiments and evaluate the solution.
5. Present their findings, in a paper or an application, a poster, and a talk.

[Back to TOC](#table-of-contents)

### Course Structure
This course is conducted online. It has two halves that run in parallel:

1. **The modules** — ten topic areas, from data science fundamentals through to AI agents, in [`docs/`](docs/). They are the technical toolbox; read the ones your project needs, when it needs them.
2. **The project** — one self-directed capstone, delivered in six staged submissions across the semester. The modules exist to serve it.

Nothing in the ten modules is assessed on its own. **Your grade comes from the project.**

#### Assessments
The project is delivered in stages so that feedback arrives while there is still time to act on it. The full timeline, and what each submission must contain, is in **[DEADLINES.md](DEADLINES.md)**.

| Stage | Fall | Spring |
| --- | --- | --- |
| Proposal — Project Overview Statement | mid-September | mid-February |
| Progress presentation | late September | late February |
| Submission 1 (3–5 pages) — Literature Review and Methodology | mid-October | mid-March |
| Submission 2 (5–8 pages) — Analysis, Results, Conclusion, Discussion | late November | late April |
| Submission 3 — Final poster | early December | early May |
| In-class presentation | mid-December | mid-May |

**Before the first deadline, set up your submission repository.** Three rules, and they matter more than they look:

1. **One GitHub repository for the entire project** — not one per submission.
2. **Its name should contain the course number**, for example `cs668-jane-doe`. A repository called `project` or `untitled-3` is one I cannot place among a class of them.
3. **Commit as you go.** The rubric marks your commit history for showing the project's progression, so a single commit the night before costs real points.

Keep it organized: `data/`, `src/`, `docs/`, `results/` for the Research track; `frontend/`, `backend/`, `data-engineering/` for the App track. Add a top-level `README.md` saying what is where. If the repository is private, add me as a collaborator — **a link I cannot open counts as nothing submitted.**

Submit the repository URL through the **Classes** page on your school's official portal. Everything else — proposals, written submissions, the poster — goes through the portal as directed in class. See [Final Submission](docs/appendix_submission/README.md).

### Final Exam and Class Project
**There is no final exam.** The capstone project is the whole assessment: a question of your own choosing, your own data, your own analysis, and a public artifact at the end — a paper and poster on the Research track, or a working application and poster on the App track.

### Grading Policy
The assessments count toward your grade as follows:

| Course work | Weight | Details |
| --- | --- | --- |
| Attendance | **5%** | Online sessions. |
| Assignments | **20%** | Work set during the semester. |
| Project deliverables | **75%** | The six staged submissions, marked against your chosen track's rubric. [Rubrics](docs/appendix_submission/README.md) |
| | **100%** | |

**A GitHub repository containing your project code is mandatory for course completion**, on both tracks. It is also graded — 15 points on the Research track, and **35 points on the App track**.

### Letter Grades

| Rounded % | 0–69 | 70–76 | 77–79 | 80–82 | 83–86 | 87–89 | 90–93 | 94–100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grade points | 1 | 2 | 2.34 | 2.67 | 3 | 3.34 | 3.67 | 4 |
| Letter grade | F | C | C+ | B- | B | B+ | A- | A |

[Back to TOC](#table-of-contents)

### Course Policies

#### During Class
Arrive on time to avoid disrupting sessions in progress. Classroom interactions stay civil, respectful, and supportive of both individual and collaborative learning. Cell phone use during lecture is prohibited — keep phones silent and out of sight. Laptops stay closed except when you are explicitly asked to use them for an activity.

#### Policies on Late Work
**There is a penalty for late submission.** The exact percentage is given in each assessment's instructions.

#### Academic Integrity and Honesty
Students in this course are required to adhere to Pace University's Academic Integrity Code. **Do not download and copy an existing project** — the capstone is your own original work, and plagiarism is handled under the Code. Individual schools and programs may have additional standards; you are responsible for knowing the policies of the programs you are enrolled in.

#### Accommodations for Disabilities
The University prohibits discrimination on the basis of disability and provides reasonable accommodations for students with disabilities. To request one, self-identify and register with the Disability Services Office for your campus — it is housed in the Counseling Center on the New York City and Pleasantville campuses. **Only the Coordinator of Disability Services can evaluate the need and arrange an accommodation**; no one else, including faculty, is authorized to do so or to contact that office on your behalf.

The full set of university policies and resources — Learning Commons, technology support, sex-based misconduct policy, self-care, and the campus resources directory — is in the [syllabus](docs/syllabus.md).

[Back to TOC](#table-of-contents)

## Course Topics

### Schedule and Learning Goals

Ten modules, grouped in three bands. **They are not a fixed weekly schedule** — read the ones your project needs, in the order your project needs them. Each module's page on the [course site](https://yiqiao-yin.github.io/pace-u-cs668/) has the full notes.

| Band | Modules | What it gives your project |
| --- | --- | --- |
| Foundation | [01](docs/01_data_science_essentials/README.md) · [02](docs/02_torch_basics/README.md) · [03](docs/03_deepspeed_basics/README.md) | The data work and the model training |
| Application | [04](docs/04_gradio_apps/README.md) · [05](docs/05_streamlit_apps/README.md) | Something a user can actually open |
| Generative AI | [06](docs/06_llm_fundamentals/README.md) · [07](docs/07_prompt_engineering/README.md) · [08](docs/08_rag_systems/README.md) · [09](docs/09_fine_tuning/README.md) · [10](docs/10_ai_agents/README.md) | LLM-backed features, grounded in your own data |

#### Module 01: Data Science Essentials
**Topics**: NumPy, pandas, matplotlib and seaborn · descriptive statistics, probability distributions, hypothesis testing, statistical inference · data cleaning, missing values, feature scaling, feature engineering, categorical variables · distributions, correlations, outlier detection · supervised vs. unsupervised learning, train/validation/test splits, evaluation metrics, cross validation.

**Learning goals**: get a messy real dataset into a state where a model can be fitted to it, and know which evaluation metric answers your research question.

**Notes**: [`docs/01_data_science_essentials/`](docs/01_data_science_essentials/README.md)

[Back to TOC](#table-of-contents)

#### Module 02: PyTorch Basics
**Topics**: tensors, broadcasting, CUDA, autograd · `torch.nn`, layer types, activations, loss functions · forward and backward propagation, SGD/Adam/AdamW, learning-rate scheduling, gradient clipping · `Dataset` and `DataLoader`, custom datasets, augmentation, batching · checkpointing, transfer learning, inference.

**Learning goals**: write a training loop you understand line by line, and save a model you can load again somewhere else.

**Notes**: [`docs/02_torch_basics/`](docs/02_torch_basics/README.md)

[Back to TOC](#table-of-contents)

#### Module 03: DeepSpeed Basics
**Topics**: ZeRO stages 1–3 and ZeRO-Infinity offloading · configuration files, batch size, gradient accumulation, FP16/BF16 mixed precision · multi-GPU and multi-node training, pipeline and model parallelism · memory profiling, throughput, communication overhead.

**Learning goals**: recognise when a model will not fit, and know which lever to pull — and when the answer is a smaller model instead.

**Notes**: [`docs/03_deepspeed_basics/`](docs/03_deepspeed_basics/README.md)

[Back to TOC](#table-of-contents)

#### Module 04: Gradio Apps
**Topics**: interfaces and components · text, image, audio, video, file and dataframe I/O · wiring a model to an interface, classification and generation demos, multi-modal apps · custom CSS, flagging, authentication, API endpoints · deployment.

**Learning goals**: put a model behind a URL someone else can use, which is also the shortest route to a demo in your poster.

**Notes**: [`docs/04_gradio_apps/`](docs/04_gradio_apps/README.md)

[Back to TOC](#table-of-contents)

#### Module 05: Streamlit Apps
**Topics**: execution model and state management · text, tables, charts, input widgets, layout containers · Plotly, matplotlib and seaborn, interactive and real-time plots, maps · inference interfaces, metric dashboards, feature importance, interactive model exploration · deployment.

**Learning goals**: build the dashboard that makes your results legible to a non-technical reader.

**Notes**: [`docs/05_streamlit_apps/`](docs/05_streamlit_apps/README.md)

[Back to TOC](#table-of-contents)

#### Module 06: LLM Fundamentals
**Topics**: transformer basics, pre-training vs. fine-tuning, parameter counts, context windows and token limits · Claude, GPT, Llama, and others · API keys, Python calls, request/response structure, rate limits, cost · capabilities and limits, hallucination and bias · inference parameters and sampling · model selection · safety, alignment, and ethics.

**Learning goals**: call a model from your own code, choose a sensible one for your task, and be able to say what it can and cannot be trusted with.

**Notes**: [`docs/06_llm_fundamentals/`](docs/06_llm_fundamentals/README.md)

[Back to TOC](#table-of-contents)

#### Module 07: Prompt Engineering
**Topics**: prompt anatomy — instructions, context, examples, constraints · iteration and evaluating prompt quality · zero-shot, task decomposition, roles, structured output, constraints · one-shot and few-shot, example selection and diversity · chain of thought, zero-shot CoT, multi-step reasoning, self-consistency, Tree of Thoughts.

**Learning goals**: get a reliable, parseable answer out of a model, and know how you would measure whether a prompt change helped.

**Notes**: [`docs/07_prompt_engineering/`](docs/07_prompt_engineering/README.md)

[Back to TOC](#table-of-contents)

#### Module 08: RAG Systems
**Topics**: RAG vs. pure LLM vs. fine-tuning · document loaders, extraction, chunking strategies, metadata · embeddings, embedding models, dimensionality tradeoffs, cosine similarity, caching · ChromaDB, Pinecone, Weaviate, FAISS, Qdrant · retrieval techniques, hybrid search, reranking, query transformation.

**Learning goals**: ground a model's answers in *your* corpus, and be able to show which retrieved passage an answer came from.

**Notes**: [`docs/08_rag_systems/`](docs/08_rag_systems/README.md)

[Back to TOC](#table-of-contents)

#### Module 09: Fine-Tuning
**Topics**: when to fine-tune vs. prompt vs. retrieve, and the cost-benefit · data collection, quality, formatting, splits, augmentation, imbalance · full fine-tuning, layer freezing, catastrophic forgetting, hardware requirements · LoRA, QLoRA, prefix tuning, prompt tuning.

**Learning goals**: judge honestly whether fine-tuning is the right answer for your project, and run a LoRA job if it is.

**Notes**: [`docs/09_fine_tuning/`](docs/09_fine_tuning/README.md)

[Back to TOC](#table-of-contents)

#### Module 10: AI Agents
**Topics**: agent vs. chatbot, ReAct, Plan-and-Execute, Reflexion, autonomy levels and human-in-the-loop · reasoning, memory, planning, tools, observation · defining tools, selection and routing, function calling, error handling, tool chains · short-term, long-term, episodic and semantic memory · multi-agent systems.

**Learning goals**: build something that takes several steps toward a goal and uses a tool to get there, and know where to put a human back in the loop.

**Notes**: [`docs/10_ai_agents/`](docs/10_ai_agents/README.md)

[Back to TOC](#table-of-contents)

## The Capstone Project

Seven steps, from a question to a presentation. The full version, with what each stage is expected to contain, is in **[Project Guidelines](docs/appendix_project_guidelines/README.md)**:

1. **Identify a question of interest** — something that interests you, from industry, government, or academia. A real problem you will address in a comprehensive study.
2. **Design your study** — review existing research; work out what data you need and how you will get it.
3. **Collect data** — published data or your own. **Do not download and copy an existing project.** This is your original work.
4. **Analyse the data** — data description, exploratory analysis, the methods you used, and your findings. **A descriptive summary is not sufficient**; you are expected to analyse.
5. **Make a poster** — clearly reflecting your analysis and findings, in the general format of an academic research paper.
6. **Final submission** — the poster, in early December (Fall) or early May (Spring).
7. **Present in class** — a brief presentation on the last day of classes.

**A well-conceived study with an appropriate analysis and a clearly written poster is graded more favourably than a poor scientific effort with a fancy analysis.**

### Two Tracks
You pick one. Both are marked out of 100 points; the point-by-point rubric for each is in **[Final Submission](docs/appendix_submission/README.md)**.

| | Research track | App track |
| --- | --- | --- |
| Research question | 10 | 10 |
| Design | Research Design — 10 | App Design — 15 |
| Data | Data Collection — 15 | Data Schema Design — 15 |
| Analysis | Data Analysis — 15 | App Analysis — 15 |
| Paper | 20 | **not required** |
| Poster | 15 | 10 |
| GitHub repository | 15 | **35** |

**The App track requires no paper, and in exchange its repository is worth 35 points.** That repository must be a genuinely runnable application: a `frontend/` folder with organized components, a `backend/` folder with API routes, and a `data-engineering/` folder documenting the database architecture. Picking the App track to avoid writing is a bad trade.

[Back to TOC](#table-of-contents)

### Poster and Paper Requirements

Write both in **[Overleaf](https://www.overleaf.com/)**. It is collaborative, needs no local LaTeX installation, produces professional typesetting, has templates for both papers and posters, and handles citations through BibTeX.

**New to LaTeX?** 📺 **[Complete LaTeX Tutorial Playlist for Beginners](https://youtube.com/playlist?list=PLE06V2Lg9GqNSkdZGTWtRXzHx4DY7ZdRd&si=i7OSqGuXB53eMAlJ)** — document structure, equations, tables and figures, citations and bibliographies, and poster building.

**The paper** (Research track; 8–12 pages excluding references) needs an Abstract of 150–250 words, Introduction, Literature Review, Methodology, Results, Discussion, Conclusion, and References. The rubric expects **10–15 scholarly sources**, in Chicago Manual of Style format, and a limitations and future-work section.

**The poster** (both tracks; 36" × 48" or A0) summarises the whole project on one page: Introduction → Methods → Results → Conclusions, readable from three or four feet away, with your name, project title, and institutional affiliation. Use clear visualizations and minimal text.

Submit both as **PDFs exported from Overleaf**, with all figures and tables properly captioned and referenced.

[Back to TOC](#table-of-contents)

## Docs

[`docs/`](docs/) holds the ten modules and the two appendices. It is also the source of the [course site](https://yiqiao-yin.github.io/pace-u-cs668/) — the same files, rendered as a searchable book with LaTeX math and diagrams. Read them either way; the site is easier to navigate, GitHub is easier to grep.

### Folder Structure

```
pace-u-cs668/
├── README.md                  # this file — the syllabus and entry point
├── DEADLINES.md               # every deliverable date, and only here
├── GETTING_STARTED_AI_TOOLS.md
├── CLAUDE.md                  # guidance for Claude Code in this repo
├── docusaurus.config.ts       # the course site
├── sidebars.ts
├── src/                       # landing page, theme, Mermaid setup
├── static/
└── docs/
    ├── intro.md
    ├── syllabus.md
    ├── 01_data_science_essentials/
    │   ├── _category_.json
    │   ├── README.md           # module overview — the category's index page
    │   ├── python_for_data_science.md
    │   ├── statistical_foundations.md
    │   ├── data_preprocessing.md
    │   ├── exploratory_data_analysis.md
    │   └── machine_learning_basics.md
    ├── 02_torch_basics/
    ├── 03_deepspeed_basics/
    ├── 04_gradio_apps/
    ├── 05_streamlit_apps/
    ├── 06_llm_fundamentals/
    ├── 07_prompt_engineering/
    ├── 08_rag_systems/
    ├── 09_fine_tuning/
    ├── 10_ai_agents/
    ├── appendix_submission/        # Final Submission — the two rubrics
    └── appendix_project_guidelines/ # Project Guidelines — steps and timeline
```

Each module folder follows the same shape: a `README.md` overview, one page per topic, and a `_category_.json` giving the module its sidebar label and position. **The numeric prefix is stripped from URLs** — `docs/01_data_science_essentials/python_for_data_science.md` is served at `/docs/data_science_essentials/python_for_data_science`.

### Building the site locally

```bash
npm install
npm start          # dev server with hot reload, on http://localhost:3000
npm run build      # production build; validates every internal link
npm run typecheck  # tsc over the config and the landing page
```

`npm run build` is the check that matters — **run it after editing any doc.** Pushing to `main` builds the site and publishes it to GitHub Pages automatically.

[Back to TOC](#table-of-contents)
