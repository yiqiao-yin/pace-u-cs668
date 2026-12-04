import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';
import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

const config: Config = {
  title: 'CS668 Analytics Capstone Project',
  tagline: 'Pace University — build comprehensive apps with generative AI and machine learning',
  favicon: 'img/favicon.svg',

  url: 'https://yiqiao-yin.github.io',
  baseUrl: '/pace-u-cs668/',
  organizationName: 'yiqiao-yin',
  projectName: 'pace-u-cs668',
  trailingSlash: false,

  // Module notes contain cross-file links written for GitHub's renderer;
  // warn rather than fail the production build on those.
  onBrokenLinks: 'warn',
  onBrokenAnchors: 'warn',

  i18n: {defaultLocale: 'en', locales: ['en']},

  markdown: {
    mermaid: true,
    hooks: {
      onBrokenMarkdownLinks: 'warn',
    },
  },

  // Registers the ELK layout engine with the Mermaid singleton before any
  // diagram renders. Mermaid 11 ships ELK as a separate package, so without
  // this a `layout: elk` diagram silently falls back to dagre.
  clientModules: ['./src/mermaid/registerElk.ts'],

  presets: [
    [
      'classic',
      {
        docs: {
          path: 'docs',
          routeBasePath: 'docs',
          sidebarPath: './sidebars.ts',
          editUrl: 'https://github.com/yiqiao-yin/pace-u-cs668/edit/main/',
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
          showLastUpdateTime: true,
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      } satisfies Preset.Options,
    ],
  ],

  themes: [
    '@docusaurus/theme-mermaid',
    // Offline full-text search. The site is static on GitHub Pages, so the
    // index is built at compile time rather than served by Algolia.
    [
      require.resolve('@easyops-cn/docusaurus-search-local'),
      {
        hashed: true,
        language: ['en'],
        highlightSearchTermsOnTargetPage: true,
        explicitSearchResultPath: true,
      },
    ],
  ],

  // KaTeX styles for the inline/display math in the module notes.
  stylesheets: [
    {
      href: 'https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css',
      type: 'text/css',
      integrity:
        'sha384-n8MVd4RsNIU0tAv4ct0nTaAbDJwPJzDEaqSD1odI+WdtXRGWt2kTvGFasHpSy3SV',
      crossorigin: 'anonymous',
    },
  ],

  themeConfig: {
    colorMode: {
      defaultMode: 'dark',
      disableSwitch: true,
      respectPrefersColorScheme: false,
    },
    // House style for every diagram on the site: ELK layout, dark-purple
    // boxes and containers, white type, grey edges. Per-diagram variation
    // comes from edge syntax (`-->` / `-.->` / `==>`) and the three fill
    // shades documented in CLAUDE.md — not from re-theming a diagram.
    mermaid: {
      theme: {light: 'dark', dark: 'dark'},
      options: {
        theme: 'base',
        layout: 'elk',
        elk: {
          // Layered is ELK's dagre-equivalent; it gives the orthogonal edge
          // routing that makes dashed/dotted edges readable when they cross.
          algorithm: 'layered',
          mergeEdges: true,
          nodePlacementStrategy: 'BRANDES_KOEPF',
        },
        flowchart: {
          curve: 'linear',
          htmlLabels: true,
          padding: 16,
          nodeSpacing: 55,
          rankSpacing: 70,
        },
        themeVariables: {
          darkMode: true,
          background: '#000000',
          fontFamily:
            "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif",
          fontSize: '15px',

          // Nodes — the mid shade of the purple ramp.
          primaryColor: '#3b2259',
          primaryBorderColor: '#7c4dcc',
          primaryTextColor: '#ffffff',
          mainBkg: '#3b2259',
          nodeBorder: '#7c4dcc',
          nodeTextColor: '#ffffff',

          // Secondary / tertiary shades, for diagrams that group by depth.
          secondaryColor: '#2a1840',
          secondaryBorderColor: '#6d4aa8',
          secondaryTextColor: '#ffffff',
          tertiaryColor: '#4d2d73',
          tertiaryBorderColor: '#9268e0',
          tertiaryTextColor: '#ffffff',

          // Subgraphs / containers — darkest, so nodes read on top of them.
          clusterBkg: '#160d20',
          clusterBorder: '#4a2f73',

          // Edges — grey, never purple, so they stay distinct from the boxes.
          lineColor: '#9a9aa4',
          edgeLabelBackground: '#0d0d10',

          textColor: '#ffffff',
          titleColor: '#ffffff',
          labelColor: '#ffffff',

          // Sequence diagrams
          actorBkg: '#3b2259',
          actorBorder: '#7c4dcc',
          actorTextColor: '#ffffff',
          actorLineColor: '#9a9aa4',
          signalColor: '#9a9aa4',
          signalTextColor: '#ffffff',
          labelBoxBkgColor: '#2a1840',
          labelBoxBorderColor: '#6d4aa8',
          labelTextColor: '#ffffff',
          loopTextColor: '#ffffff',
          noteBkgColor: '#160d20',
          noteBorderColor: '#4a2f73',
          noteTextColor: '#ffffff',
          activationBkgColor: '#4d2d73',
          activationBorderColor: '#9268e0',
          sequenceNumberColor: '#ffffff',

          // State / class diagrams
          labelBackgroundColor: '#0d0d10',
          altBackground: '#160d20',
          compositeBackground: '#160d20',
          compositeBorder: '#4a2f73',
          compositeTitleBackground: '#1f1230',
          transitionColor: '#9a9aa4',
          transitionLabelColor: '#ffffff',
          stateBkg: '#3b2259',
          stateBorder: '#7c4dcc',
          classText: '#ffffff',
        },
      },
    },
    navbar: {
      title: 'CS668',
      items: [
        {
          type: 'docSidebar',
          sidebarId: 'courseSidebar',
          position: 'left',
          label: 'Course Modules',
        },
        {
          to: '/docs/appendix_project_guidelines/',
          label: 'Capstone',
          position: 'left',
        },
        {
          href: 'https://github.com/yiqiao-yin/pace-u-cs668',
          label: 'GitHub',
          position: 'right',
        },
      ],
    },
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Course',
          items: [
            {label: 'Introduction', to: '/docs/intro'},
            {label: 'Syllabus', to: '/docs/syllabus'},
            {label: 'Project Guidelines', to: '/docs/appendix_project_guidelines/'},
            {label: 'Final Submission', to: '/docs/appendix_submission/'},
          ],
        },
        {
          title: 'Resources',
          items: [
            {label: 'Overleaf (LaTeX)', href: 'https://www.overleaf.com/'},
            {label: 'LaTeX tutorial playlist', href: 'https://youtube.com/playlist?list=PLE06V2Lg9GqNSkdZGTWtRXzHx4DY7ZdRd'},
            {label: 'GitHub repository', href: 'https://github.com/yiqiao-yin/pace-u-cs668'},
          ],
        },
      ],
      copyright: `Copyright © ${new Date().getFullYear()} Yiqiao Yin — CS668, Pace University.`,
    },
    prism: {
      theme: prismThemes.vsDark,
      darkTheme: prismThemes.vsDark,
      additionalLanguages: ['python', 'bash', 'json', 'yaml'],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
