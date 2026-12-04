---
sidebar_position: 1
sidebar_label: "Introduction"
slug: /intro
---

# CS668: Analytics Capstone

Welcome. This is the course book for **CS668 Analytics Capstone Project** at Pace University — ten modules of technical material, two appendices of course admin, and one project that is the whole point of it.

The capstone asks you to apply the entire data science process to a real problem of your own choosing: identify a question or opportunity, collect and process actual data, apply appropriate analytic methods, and present what you found. The problem and the data come from the same places they would in industry, government, or academic research — which is to say, they are not clean, and nobody hands them to you.

**This course requires a great deal of self-directed work and the ability to manage time and meet deadlines.** That sentence is in the syllabus, and it is the most accurate sentence in it.

## How the semester works

Nothing in the ten modules is assessed on its own. Your grade comes from the project, delivered in six staged submissions so that feedback reaches you while there is still time to act on it.

```mermaid
flowchart LR
    subgraph Define["Define"]
        Question[Research question]
        Design[Study design]
    end

    subgraph Build["Build"]
        Data[Data collection]
        Analysis[Analysis]
    end

    subgraph Deliver["Deliver"]
        Paper[Paper or app]
        Poster[Poster]
        Talk[In-class talk]
    end

    Question --> Design
    Design --> Data
    Data --> Analysis
    Analysis --> Paper
    Paper --> Poster
    Poster --> Talk

    Analysis -.-> Data
    Design -.-> Question

    linkStyle 6,7 stroke-dasharray: 2 4

    class Question,Design shade1
    class Data,Analysis shade2
    class Paper,Poster,Talk shade3
```

The solid path is the one you walk. The dotted arrows back are the ones everybody actually walks too: analysis that sends you back for more data, and a design that forces you to sharpen the question. Budget for them.

| Stage | Fall | Spring |
|-------|------|--------|
| **Proposal** — Project Overview Statement | mid-September | mid-February |
| **Progress presentation** | late September | late February |
| **Submission 1** (3–5 pages) — Literature Review, Methodology | mid-October | mid-March |
| **Submission 2** (5–8 pages) — Analysis, Results, Conclusion | late November | late April |
| **Submission 3** — Final poster | early December | early May |
| **In-class presentation** | mid-December | mid-May |

Exact dates are set each semester and announced in class. What each submission must contain is in [Project Guidelines](/docs/appendix_project_guidelines/).

## Pick a track early

There are two ways to do this course, marked against two different rubrics. Read both in week one — the choice shapes everything after it.

| | Research track | App track |
|---|---|---|
| You produce | A paper and a poster | A working application and a poster |
| Paper | **20 points** | **not required** |
| Repository | 15 points | **35 points** |
| Heaviest components | Data collection, data analysis, paper | App design, data schema, app analysis, repository |

**The App track has no paper, and in exchange its repository is worth more than a third of the mark** — frontend, backend, and data-engineering folders, documented well enough that someone else can run it. Choosing it to avoid writing is a bad trade.

Both rubrics, point by point, are in [Final Submission](/docs/appendix_submission/).

## The ten modules

These are your toolbox, not a syllabus to march through. **Read the ones your project needs, when it needs them** — a project that never trains a neural network has no reason to read module 03.

### Foundation modules

| Module | Description | Prerequisites |
|--------|-------------|---------------|
| **[01 - Data Science Essentials](/docs/data_science_essentials/)** | Python, statistics, data preprocessing, and ML basics | Python basics |
| **[02 - PyTorch Basics](/docs/torch_basics/)** | Tensors, neural networks, training loops | Module 01 |
| **[03 - DeepSpeed Basics](/docs/deepspeed_basics/)** | Distributed training and memory optimization | Module 02 |

### Application modules

| Module | Description | Prerequisites |
|--------|-------------|---------------|
| **[04 - Gradio Apps](/docs/gradio_apps/)** | Build interactive ML interfaces | Module 02 |
| **[05 - Streamlit Apps](/docs/streamlit_apps/)** | Create data science dashboards | Module 01 |

### Generative AI modules

| Module | Description | Prerequisites |
|--------|-------------|---------------|
| **[06 - LLM Fundamentals](/docs/llm_fundamentals/)** | Understanding large language models | Module 01 |
| **[07 - Prompt Engineering](/docs/prompt_engineering/)** | Crafting effective prompts | Module 06 |
| **[08 - RAG Systems](/docs/rag_systems/)** | Retrieval-augmented generation | Modules 06, 07 |
| **[09 - Fine-Tuning](/docs/fine_tuning/)** | Customizing LLMs for specific tasks | Modules 02, 06 |
| **[10 - AI Agents](/docs/ai_agents/)** | Building autonomous AI systems | Modules 06, 07, 08 |

If you are on the App track, modules 04 and 05 are the shortest route to something a user can open, and modules 06–10 are where most of the interesting application ideas come from.

## Getting started

### Prerequisites

- **CS 666**, minimum grade of C. Open to Data Science Majors.
- Basic Python programming knowledge
- Familiarity with the command line / terminal
- A computer with Python 3.8+ installed
- *(Optional)* Access to a GPU, for the deep learning modules

### Environment setup

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install core dependencies
pip install numpy pandas matplotlib scikit-learn
pip install torch torchvision
pip install transformers datasets
pip install gradio streamlit
pip install openai anthropic
```

Install only what your project actually uses, and **write it down as you go**:

```bash
pip freeze > requirements.txt
```

Both rubrics mark the repository on whether someone else can run it, and that comes down almost entirely to whether your dependencies are recorded.

### The main tool

This course uses **Claude Code** as its primary tool. If you have never used a coding assistant, read [Getting Started with AI Tools](https://github.com/yiqiao-yin/pace-u-cs668/blob/main/GETTING_STARTED_AI_TOOLS.md) before you start — it covers how to ask, how to use it as a tutor rather than a ghostwriter, and the diagram and LaTeX conventions used throughout this course.

Your paper and poster are written in LaTeX, in [Overleaf](https://www.overleaf.com/). There is a [beginner's video playlist](https://youtube.com/playlist?list=PLE06V2Lg9GqNSkdZGTWtRXzHx4DY7ZdRd) if LaTeX is new to you.

## How to use this book

1. **Start with the question, not the tooling.** Read [Project Guidelines](/docs/appendix_project_guidelines/) and both [rubrics](/docs/appendix_submission/) first. Write your research question against the 10-point rubric before you write any code.
2. **Then read the modules your project needs** — out of order is fine and expected.
3. **Experiment.** Modify the examples rather than reading them.
4. **Commit as you go.** The rubric marks your commit history for showing the project's progression; one commit the night before costs real points.

## Learning outcomes

By the end of this course you will be able to:

- Take a problem of your own choosing from question to defended conclusion
- Design a study, justify a methodology in writing, and name its limitations
- Collect, document, and analyse real data that nobody cleaned for you
- Build and train models with PyTorch, and serve them behind an interface
- Work with large language models through APIs, prompt them deliberately, ground them in your own data with RAG, fine-tune them, and build agents on top of them
- Communicate all of it in a paper, a poster, and a talk

## Support and resources

- **[GitHub repository](https://github.com/yiqiao-yin/pace-u-cs668)** — the source of this book, and every example in it
- **[Syllabus](/docs/syllabus)** — grading, policies, and university resources including the Learning Commons, Student Accessibility Services, and the Counseling Center
- **Email** — response time is 24–48 hours

---

**Next step**: read the [Project Guidelines](/docs/appendix_project_guidelines/), then pick your first module — most projects start with [Module 01 - Data Science Essentials](/docs/data_science_essentials/).
