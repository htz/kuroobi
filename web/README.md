# KUROOBI site

The KUROOBI site and Kuroobi for web, built with Astro: Japanese at `/`, English under `/en/`.
The engine is `crates/web` (kuroobi_ai.wasm) running in a worker. On a cross-origin isolated page it is the
threaded build (wasm32-wasip1-threads), searching on up to 8 threads lent as workers (`kuroobi_ai_thread.js`);
elsewhere the single-threaded one.

## Develop

```sh
npm ci
scripts/engine.sh   # builds both kuroobi_ai.wasm; puts them and model/ in public/engine/
npm run dev
```

The model the site serves is three files kept in git. Two are `nnue_to_web`'s output: `model/eval.bin`, the network
(`cargo run -p train --release --features nnue-web --bin nnue_to_web IN.bin OUT.bin`), and `model/endgame.bin`,
the far smaller network that orders the solve at 20 empties and below, trained apart
(`cargo run -p train --release --no-default-features --features order-nnue --bin nnue_to_web -- --order IN.bin OUT.bin`).
Before `nnue_to_web`, the network's ProbCut table is measured into `IN.bin`, with a build of its own since the tool
searches with the network it measures (without a table the page searches without ProbCut):

```sh
cargo run -p train --release --features nnue-web --bin nnue_mpccalib -- --max 600 --max-depth 16 \
  --min-empties 14 --max-empties 50 --write IN.bin <file.rec>...
```

The third, `model/book.bin`, is the book, packed for the web from Akira Hasegawa's Egaroucid book (`book.egbk3`):
every position up to move 14, and past it, up to move 34, those at least 1024 of the book's lines run through. The
engine plays from it with the app's own variety.

```sh
cargo build -p train --release --bin book_to_web
target/release/book_to_web book.egbk3 web/model/book.bin 14 1024
```
`public/engine/` is generated and stays out of git.

`endgame.bin` is trained on positions of 14-22 empties only (stages 38-46), starting from `model/eval.bin`'s
tables, and the epoch kept is the best mean error over those stages. From the repository root, with training
records as `<file.rec>` and held-out ones as `<val.rec>`:

```sh
cargo build -p train --release --features order-nnue
target/release/nnue_train --order --init-from-web web/model/eval.bin --select-stages 38-46 \
  --gpu --interleave --epochs 20 --adam --minibatch 65536 --lr 0.005 --wd 0.01 --sym-train --factor-heads \
  --cosine --lookahead --max-examples 100000000 --min-ply 38 --max-ply 46 \
  --drop-random --search-value-to-ply 32 \
  --val <val.rec> --val-cap 250000 --val-by-stage --threads 8 --out order-f32.bin <file.rec>...
cargo build -p train --release --no-default-features --features order-nnue --bin nnue_to_web
target/release/nnue_to_web --order order-f32.bin web/model/endgame.bin
```

## Notes

One file per article and language: `src/content/notes/ja/<slug>.mdx` and `src/content/notes/en/<slug>.mdx`,
with `title`, `summary`, `date` and `tags` (`src/content.config.ts`). `<Position kifu="f5d6c3" caption="…" />`
draws a position with a link to it in Study.

## Deploy

The site is served from an S3 bucket through CloudFront; the infrastructure lives elsewhere. GitHub Actions
deploys from `main`, and only from there:

- `deploy-site.yml` (pages, scripts, the wasm), started by hand, builds the version given as `ref` and uploads it
  once `crates/web/check_engine.mjs` finds that a page can start the engine and that it reads the model being served.
  The default is the last version that passes: `main`'s engine needs a network retrained with the current patterns.
- `deploy-model.yml` (`model/`, whenever it changes) uploads `eval.bin`, `endgame.bin` and `book.bin` and points `engine/model.json` at them.

Both assume a role through GitHub's OIDC and read the repository variables `AWS_REGION`,
`AWS_DEPLOY_ROLE_ARN`, `KUROOBI_WEB_BUCKET` and `KUROOBI_WEB_DISTRIBUTION_ID`.

Every page needs `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`
for the threaded engine (`npm run dev` and `npm run preview` send them; the distribution must too). Without
them the page is not isolated and the engine runs on one thread.

The wasm and the model are named by their hash (`engine/kuroobi_ai-<hash>.wasm`,
`engine/kuroobi_ai-mt-<hash>.wasm`, `engine/eval-<hash>.bin`, `engine/endgame-<hash>.bin`, `engine/book-<hash>.bin`)
and cached for a year. The site names its wasm at build time; the model it finds at run time in
`engine/model.json`, which is never cached and also gives the files' sizes (and what each downloads as, for
the notes' live figures), so a new model needs no new
site. All of them go up brotli-compressed, since CloudFront compresses only files up to 10 MB. Pages are checked
again on every visit. The distribution must serve `dir/index.html` for `dir/` and `/404.html` for missing
paths.
