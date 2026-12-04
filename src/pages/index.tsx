import type {ReactNode} from 'react';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import styles from './index.module.css';

type Module = {
  num: string;
  title: string;
  blurb: string;
  to: string;
};

const MODULES: Module[] = [
  {num: '01', title: 'Data Science Essentials', blurb: 'Python, statistics, preprocessing, EDA, ML basics.', to: '/docs/data_science_essentials/'},
  {num: '02', title: 'PyTorch Basics', blurb: 'Tensors, networks, training loops, data loading.', to: '/docs/torch_basics/'},
  {num: '03', title: 'DeepSpeed Basics', blurb: 'ZeRO, distributed and memory-efficient training.', to: '/docs/deepspeed_basics/'},
  {num: '04', title: 'Gradio Apps', blurb: 'Interactive interfaces for your models.', to: '/docs/gradio_apps/'},
  {num: '05', title: 'Streamlit Apps', blurb: 'Dashboards and data applications.', to: '/docs/streamlit_apps/'},
  {num: '06', title: 'LLM Fundamentals', blurb: 'Tokens, context, inference, model choice, safety.', to: '/docs/llm_fundamentals/'},
  {num: '07', title: 'Prompt Engineering', blurb: 'Few-shot, chain of thought, prompt patterns.', to: '/docs/prompt_engineering/'},
  {num: '08', title: 'RAG Systems', blurb: 'Embeddings, vector search, retrieval pipelines.', to: '/docs/rag_systems/'},
  {num: '09', title: 'Fine-Tuning', blurb: 'LoRA, PEFT, training data preparation.', to: '/docs/fine_tuning/'},
  {num: '10', title: 'AI Agents', blurb: 'Tool use, function calling, multi-agent systems.', to: '/docs/ai_agents/'},
];

type Deliverable = {
  label: string;
  title: string;
  blurb: string;
  to: string;
};

const DELIVERABLES: Deliverable[] = [
  {
    label: 'Guidelines',
    title: 'Project Guidelines',
    blurb: 'The seven steps from research question to in-class presentation, and the deliverable timeline.',
    to: '/docs/appendix_project_guidelines/',
  },
  {
    label: 'Rubrics',
    title: 'Final Submission',
    blurb: 'Research track and App track rubrics, 100 points each, plus how to submit the repository.',
    to: '/docs/appendix_submission/',
  },
  {
    label: 'Policies',
    title: 'Syllabus',
    blurb: 'Evaluation weights, grade ranges, conduct, and university resources.',
    to: '/docs/syllabus',
  },
];

function Hero() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <header className={styles.hero}>
      <div className={styles.heroInner}>
        <p className={styles.eyebrow}>Pace University</p>
        <h1 className={styles.heroTitle}>{siteConfig.title}</h1>
        <p className={styles.heroSubtitle}>
          Apply the whole data science process to a real problem of your own
          choosing — from research question and data collection through
          analysis, a built application, a paper, and a poster.
        </p>
        <div className={styles.heroButtons}>
          <Link className={styles.primaryBtn} to="/docs/intro">
            Start the course
          </Link>
          <Link className={styles.secondaryBtn} to="/docs/appendix_project_guidelines/">
            Capstone project
          </Link>
        </div>
      </div>
    </header>
  );
}

function ModuleGrid() {
  return (
    <section className={styles.gridSection}>
      <h2 className={styles.sectionTitle}>Course modules</h2>
      <div className={styles.grid}>
        {MODULES.map((m) => (
          <Link key={m.num} to={m.to} className={styles.card}>
            <span className={styles.cardNum}>{m.num}</span>
            <span className={styles.cardTitle}>{m.title}</span>
            <span className={styles.cardBlurb}>{m.blurb}</span>
          </Link>
        ))}
      </div>
    </section>
  );
}

function DeliverableRow() {
  return (
    <section className={styles.gridSection}>
      <h2 className={styles.sectionTitle}>Your capstone</h2>
      <div className={styles.wideGrid}>
        {DELIVERABLES.map((d) => (
          <Link key={d.title} to={d.to} className={styles.card}>
            <span className={styles.cardNum}>{d.label}</span>
            <span className={styles.cardTitle}>{d.title}</span>
            <span className={styles.cardBlurb}>{d.blurb}</span>
          </Link>
        ))}
      </div>
    </section>
  );
}

export default function Home(): ReactNode {
  return (
    <Layout
      title="Home"
      description="CS668 Analytics Capstone Project — Pace University course notes.">
      <Hero />
      <main>
        <ModuleGrid />
        <DeliverableRow />
      </main>
    </Layout>
  );
}
