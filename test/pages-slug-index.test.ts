import { afterAll, beforeAll, describe, expect, test } from 'bun:test';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import { SCHEMA_SQL } from '../src/core/schema-embedded.generated.ts';

let engine: PGLiteEngine;

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  await engine.initSchema();
});

afterAll(async () => {
  await engine.disconnect();
});

describe('pages slug index', () => {
  test('fresh brains have a valid nonunique single-column slug index', async () => {
    const indexes = await engine.executeRaw<{
      indisvalid: boolean;
      indisready: boolean;
      indisunique: boolean;
      definition: string;
    }>(`SELECT indisvalid, indisready, indisunique, pg_get_indexdef(indexrelid) AS definition
        FROM pg_index WHERE indexrelid = 'public.idx_pages_slug'::regclass`);
    expect(indexes).toEqual([{
      indisvalid: true,
      indisready: true,
      indisunique: false,
      definition: 'CREATE INDEX idx_pages_slug ON public.pages USING btree (slug)',
    }]);
  });

  test('the embedded bootstrap index is idempotent', async () => {
    const statement = SCHEMA_SQL.split(';').find(sql =>
      sql.includes('CREATE INDEX IF NOT EXISTS idx_pages_slug ON pages (slug)'));
    expect(statement).toBeDefined();
    await engine.executeRaw(statement!);
    await engine.executeRaw(statement!);
    const indexes = await engine.executeRaw<{ count: number }>(
      `SELECT count(*)::int AS count FROM pg_indexes
       WHERE schemaname = 'public' AND indexname = 'idx_pages_slug'`);
    expect(indexes[0]?.count).toBe(1);
  });
});
