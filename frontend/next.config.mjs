/** Static export: `npm run build` writes plain HTML, CSS and JS to out/, served by any static host.
 *  Sign-in runs in the browser with Supabase; the analysis server is backend/app.py. */
const nextConfig = {
  output: 'export',
  trailingSlash: true,
  images: { unoptimized: true },
  reactStrictMode: true,
};
export default nextConfig;
