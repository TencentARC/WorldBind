"""Frozen LagerNVS Stage2-v3 sampling primitives.

The two sampler modules are copied byte-for-byte from the v4 slim package that
matches the step-5500 checkpoint.  Keep the hashes here so an accidental local
rewrite is immediately visible in review/preflight.
"""

LATENT_9X9_SAMPLER_SHA256 = "78501770ecec1b7b0ba2a3c76b5292f3ec60ae6b4c225e957a725f91b93867d7"
OSP_LATENT_9X9_SAMPLER_SHA256 = "e50eb074bcf9ca0d9f93e2dc48adab1483b95c5f2c727bf8836fe04591c36b99"

__all__ = [
    "LATENT_9X9_SAMPLER_SHA256",
    "OSP_LATENT_9X9_SAMPLER_SHA256",
]
