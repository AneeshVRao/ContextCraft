"""git blame --porcelain parsing must only take hashes from header lines."""

from __future__ import annotations

from contextcraft.git.blame import _parse_porcelain

H1 = "a" * 40
H2 = "b" * 40

PORCELAIN = "\n".join(
    [
        f"{H1} 1 1 2",
        "author Alice",
        "author-mail <alice@example.com>",
        "author-time 1700000000",
        "author-tz +0000",
        "committer Alice",
        "summary feat: a commit summary that is easily longer than forty chars",
        f"previous {H2} src/app.py",
        "filename src/app.py",
        "\tdef f():",
        f"{H1} 2 2",
        "\t    return 1",
        f"{H2} 3 3 1",
        "author Bob",
        "author-time 1700000000",
        "summary short",
        "filename src/app.py",
        "\tx = 1",
        "",
    ]
)


def test_hashes_come_from_header_lines_only() -> None:
    blame = _parse_porcelain(PORCELAIN)
    assert {n: b.commit_hash for n, b in blame.items()} == {1: H1, 2: H1, 3: H2}
    assert (blame[1].author, blame[3].author) == ("Alice", "Bob")
