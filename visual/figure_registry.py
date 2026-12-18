#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Semantic figure registration and deterministic run manifests."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


class FigureRegistry:
    schema_version = 1

    def __init__(self, output_root='./figure', run_id=None, strict=False):
        self.output_root = Path(output_root).resolve()
        now = datetime.now(timezone.utc)
        self.created_at = now.isoformat()
        self.run_id = run_id or f'{now.strftime("%Y%m%dT%H%M%S.%fZ")}-pid{os.getpid()}'
        self.strict = bool(strict)
        self._claims = {}
        self.figures = []
        self.duplicates = []
        self.errors = []
        self.scales = {}
        self.feature_schema = None

    def _relative(self, path):
        if path is None or str(path) == '':
            return ''
        path = Path(path)
        resolved = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
        try:
            return resolved.relative_to(self.output_root).as_posix()
        except ValueError:
            return resolved.as_posix()

    def claim(self, semantic_key, *, path, **metadata):
        relative = self._relative(path)
        if semantic_key in self._claims:
            previous = self._claims[semantic_key]
            duplicate = {'semantic_key': semantic_key, 'path': relative,
                         'claimed_path': previous, 'status': 'duplicate_suppressed'}
            self.duplicates.append(duplicate)
            if self.strict and previous != relative:
                raise ValueError(
                    f'figure semantic key {semantic_key!r} already claimed by {previous!r}')
            return False
        self._claims[semantic_key] = relative
        return True

    def register_existing(self, path, semantic_key, *, status='generated', **metadata):
        relative = self._relative(path)
        claimed = self._claims.get(semantic_key)
        if claimed is None:
            self._claims[semantic_key] = relative
        elif claimed != relative and self.strict:
            raise ValueError(f'figure path mismatch for {semantic_key}: {claimed} != {relative}')
        entry = {'semantic_key': semantic_key, 'path': relative, 'status': status}
        entry.update({k: v for k, v in metadata.items() if v is not None})
        self.figures.append(entry)
        return entry

    def register_skipped(self, semantic_key, *, reason, path=None, **metadata):
        return self.register_existing(path or '', semantic_key, status='skipped',
                                      reason=str(reason), **metadata)

    def register_failed(self, semantic_key, *, error, path=None, **metadata):
        entry = self.register_existing(path or '', semantic_key, status='failed',
                                       error=str(error), **metadata)
        self.errors.append(entry.copy())
        return entry

    def add_scale(self, scale_key, metadata):
        self.scales[str(scale_key)] = dict(metadata)

    def set_feature_schema(self, schema):
        self.feature_schema = schema

    def manifest(self):
        return {
            'schema_version': self.schema_version,
            'run_id': self.run_id,
            'created_at': self.created_at,
            'output_root': self.output_root.as_posix(),
            'feature_schema': self.feature_schema,
            'scales': dict(sorted(self.scales.items())),
            'figures': sorted(self.figures, key=lambda row: (row['semantic_key'], row['path'])),
            'deduplicated': sorted(self.duplicates, key=lambda row: (row['semantic_key'], row['path'])),
            'errors': self.errors,
        }

    @staticmethod
    def _atomic_text(path, text):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
        os.close(fd)
        try:
            Path(temp).write_text(text, encoding='utf-8')
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def write_manifest(self, path=None):
        path = Path(path or self.output_root / 'figure_manifest.json')
        payload = self.manifest()
        self._atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        csv_path = path.with_suffix('.csv')
        rows = payload['figures'] + payload['deduplicated']
        fields = sorted({key for row in rows for key in row}) if rows else ['semantic_key', 'path', 'status']
        fd, temp = tempfile.mkstemp(prefix=f'.{csv_path.name}.', suffix='.tmp', dir=csv_path.parent)
        os.close(fd)
        try:
            with open(temp, 'w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(rows)
            os.replace(temp, csv_path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        return path, csv_path
