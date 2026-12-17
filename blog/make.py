#!/usr/bin/env python3
from datetime import date as Date
from html import escape
import re
from pathlib import Path


posts = [
    {
        'title': 'Multiscale Matrix Decompositions',
        'date': '2025-04-18',
        'href': '../files/mat1850.pdf',
    },
    # {
    #     'title': 'Geometry Adaptive Representations in Diffusion Models',
    #     'date': '2025-04-20',
    #     'href': '../files/mat1525.pdf',
    # },
]
md_dir = Path("md")
placeholder_dir = Path("md/placeholder")

def format_date(value):
    return Date.fromisoformat(value).strftime("%d %b, %Y")


md_files = list(md_dir.glob("*.md")) + list(placeholder_dir.glob("*.md"))

for f in md_files:
    content = f.read_text()
    
    # Extract YAML frontmatter
    match = re.match(r'^---\s*\n(.*?)\n---', content, re.DOTALL)
    if not match:
        continue
    
    frontmatter = match.group(1)
    title = re.search(r'^title:\s*(.+)$', frontmatter, re.MULTILINE)
    date = re.search(r'^date:\s*(.+)$', frontmatter, re.MULTILINE)
    blog_tag = re.search(r'^blog-tag:\s*(.+)$', frontmatter, re.MULTILINE)
    
    if title and date and blog_tag:
        t = title.group(1).strip().strip('"').strip("'")
        d = date.group(1).strip().strip('"').strip("'")
        tag = blog_tag.group(1).strip().strip('"').strip("'")
        posts.append({
            'title': t,
            'date': d,
            'href': f'posts/{tag}/'
        })

# Sort by date, newest first
posts.sort(key=lambda x: x['date'], reverse=True)

# Output markdown
for p in posts:
    print(f"- [{p['date']}] [{p['title']}]({p['href']})")

html = '<ul class="post-list">\n'
for p in posts:
    html += (
        f'  <li class="post-item"><time class="date" datetime="{escape(p["date"], quote=True)}">'
        f'{format_date(p["date"])}</time>'
        f'<a class="post-link" href="{escape(p["href"], quote=True)}">'
        f'{escape(p["title"])}</a></li>\n'
    )

html += "</ul>"

Path("index_list.html").write_text(html + "\n")
