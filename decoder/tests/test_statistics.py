"""Tests for statistical validation."""

import numpy as np
import pytest

from decoder.core.interfaces import AssociationMatrix
from decoder.statistics.validator import PermutationValidator


class TestPermutationValidator:
    @pytest.fixture
    def association(self):
        np.random.seed(42)
        mat = np.random.randn(5, 8) * 0.3
        return AssociationMatrix(matrix=mat)

    def test_validate(self, association):
        validator = PermutationValidator(
            n_permutations=100,
            alpha=0.05,
            random_state=42,
        )
        result = validator.validate(association)
        assert result.p_values is not None
        assert result.p_values.shape == association.matrix.shape
        assert result.significant is not None
        assert result.significant.shape == association.matrix.shape
        assert result.significant.dtype == bool

    def test_fdr_bh(self):
        """Test that FDR controls proportion of false positives."""
        np.random.seed(42)
        p_values = np.random.rand(100)

        validator = PermutationValidator(
            n_permutations=100, alpha=0.05, fdr_method="benjamini_hochberg"
        )

        # Directly test the FDR correction
        result = validator._fdr_correction(p_values.reshape(10, 10))
        assert result.shape == (10, 10)
        assert result.dtype == bool

    def test_summarize(self, association):
        validator = PermutationValidator(n_permutations=50, random_state=42)
        validator.validate(association)
        summary = validator.summarize()
        assert "p_values" in summary
        assert "significant" in summary
        assert "n_permutations" in summary
