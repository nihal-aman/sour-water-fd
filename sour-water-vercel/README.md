# Sour Water Diagnostics frontend

Edit `index.html` and `dashboard.css`, then regenerate the stylesheet with:

```sh
npm ci
npm run build:css
```

Commit `static/style.css` with the source changes. Vercel serves the compiled stylesheet and proxies the existing scoring API through `vercel.json`.

The dashboard uses [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss) and [tw-animate-css](https://github.com/Wombosvideo/tw-animate-css) for its fade and slide transitions. The animation package's MIT notice is in `LICENSE-tw-animate-css`.
