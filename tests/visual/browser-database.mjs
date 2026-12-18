// Check overrides before createdb or dropdb. Keep generated names below PostgreSQL's 63-byte limit.
export function browserPrefix(fallback) {
  const prefix = process.env.TEST_DB_PREFIX ?? fallback;
  if (!/^factory_ledger_test[a-z0-9_]{0,11}$/.test(prefix))
    throw new Error('Use a factory_ledger_test prefix of at most 30 lowercase identifier characters');
  return prefix;
}
