# blog

## Workflow

Add or edit posts in `blog/md/`, then rebuild from `blog/`:

```sh
cp ~/Documents/obsidian/blog/doc.md md/
./build.sh
```

That regenerates:

- `posts/<blog-tag>/index.html` for each Markdown post
- `index_list.html` from the posts in `md/`
- `index.html` from `index_header.html`, `index_list.html`, and `index_footer.html`

The homepage links to the blog index through the Home / Blog navigation.
Article pages omit the site header and navigation while keeping the article title.

Use `md/placeholder/` for items that should appear in the index without generating a full post page.

PDF links are listed alongside posts in the same date-sorted index. Their entries
are defined at the top of `make.py`; the diffusion entry is commented out there.
