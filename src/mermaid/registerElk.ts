/**
 * Teaches Mermaid how to lay out with ELK.
 *
 * Mermaid 11 moved the ELK engine into `@mermaid-js/layout-elk`, which must be
 * registered against the Mermaid singleton before the first render. Docusaurus'
 * `@docusaurus/theme-mermaid` imports that same singleton, so registering here
 * is enough — `layout: 'elk'` in `docusaurus.config.ts` then applies to every
 * diagram on the site. Without this the config is accepted and silently falls
 * back to dagre, which is the failure mode to watch for: diagrams still render,
 * just with the wrong edge routing.
 */
import ExecutionEnvironment from '@docusaurus/ExecutionEnvironment';

if (ExecutionEnvironment.canUseDOM) {
  void (async () => {
    const [{default: mermaid}, {default: elkLayouts}] = await Promise.all([
      import('mermaid'),
      // Deep import on purpose. `@mermaid-js/layout-elk` declares only an
      // `import` condition for ".", which the server-side bundle — resolved
      // with `require` conditions — cannot satisfy, so the bare specifier
      // fails the production build even though this code only ever runs in a
      // browser. The package's `"./*"` export makes this path public API.
      import('@mermaid-js/layout-elk/dist/mermaid-layout-elk.core.mjs'),
    ]);
    mermaid.registerLayoutLoaders(elkLayouts);
  })();
}
