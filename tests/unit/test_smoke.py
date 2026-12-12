"""Smoke tests to ensure the package imports correctly."""


def test_package_imports() -> None:
    """Test that the storyforge package can be imported."""
    import storyforge
    assert storyforge is not None


def test_domain_imports() -> None:
    """Test that the domain module can be imported."""
    import storyforge.domain
    assert storyforge.domain is not None


def test_application_imports() -> None:
    """Test that the application module can be imported."""
    import storyforge.application
    assert storyforge.application is not None


def test_infrastructure_imports() -> None:
    """Test that the infrastructure module can be imported."""
    import storyforge.infrastructure
    assert storyforge.infrastructure is not None


def test_presentation_imports() -> None:
    """Test that the presentation module can be imported."""
    import storyforge.presentation
    assert storyforge.presentation is not None