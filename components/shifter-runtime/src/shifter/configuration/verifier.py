"""Resolve the workload policy for SHI target verification."""

A4_VERIFIER_MIN_COLUMNS = 32


def a4_verification_enabled(configuration):
    """Prepare A4 verifier bindings only if the configured batch can reach the cutoff."""
    depth = configuration['mtp_depth']
    return (configuration.get('verifier_activation') != 'a8' and depth > 0
            and configuration['capacity'] * (depth + 1) >= A4_VERIFIER_MIN_COLUMNS)
