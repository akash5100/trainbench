---
name: read-arxiv-paper
description: Use this skill when asked to read an arxiv paper given an arxiv URL
---

You will be given a URL of an arxiv paper, for example:

https://www.arxiv.org/abs/2601.07372

### Part 1: Normalize the URL

The goal is to fetch the TeX Source of the paper (not the PDF!), the URL always looks like this:

https://www.arxiv.org/src/2601.07372

Notice the `/src/` in the url. Once you have the URL:

### Part 2: Download the paper source

Fetch the url to `~/.cache/knowledge/{arxiv_id}.tar.gz`.

(If the file already exists, there is no need to re-download it).

### Part 3: Unpack the file in that folder

Unpack the contents into `~/.cache/knowledge/{arxiv_id}` directory.

### Part 4: Locate the entrypoint

Every latex source usually has an entrypoint, such as `main.tex` or something like that.

### Part 5: Read the paper

Once you've found the entrypoint, read the contents and then recurse through all other relevant source files to read the paper.

### Part 6: Report

Once you've read the paper, produce a summary of the paper into a markdown file at `~/.cache/knowledge/{arxiv_id}/summary_{tag}.md` (so it stays alongside the cached TeX source and does not pollute the repository root). Notice that:
1. Generate a reasonable `tag` like `conditional_memory` or `muon_subspace` given the paper, and make sure the file doesn't exist yet so you're not overwriting files.
2. In your final chat reply, provide a clickable `file://` link to the generated summary file so the user can click to open it directly in the IDE, along with only a concise high-level takeaway (do not repeat the full summary in chat).

As for the summary itself, remember that you're processing this paper within the context of the `trainbench` repository, so most often we will be interested in how to apply the paper and its lessons to `trainbench` and its experiments. Therefore, feel free to remind yourself of the related `trainbench` code by reading the relevant parts, and explicitly make the connection of how this paper might relate to `trainbench` or what ideas we might try.
