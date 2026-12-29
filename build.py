#!/usr/bin/env python3
"""Écrit dans www/ le menu des sites de tekio.org (sites.js, sites.css)."""

from pathlib import Path

from moteur_publication.sites import construire

construire(Path(__file__).resolve().parent / "www", "https://tekio.org/codia/")
