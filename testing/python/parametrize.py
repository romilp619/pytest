# mypy: allow-untyped-defs
"""Regression tests for parametrized exception instances keeping test frames alive."""

from __future__ import annotations

from _pytest.pytester import Pytester


def test_parametrized_exception_raise_does_not_keep_test_frame(
    pytester: Pytester,
) -> None:
    """Raising a shared exception instance must not pin the test frame (#15483).

    The follow-up test is what drops ``sys.last_traceback``. pytest keeps that
    reference for the last failure until the next test call starts; the
    parametrize mark holds the exception for the whole session.
    """
    pytester.makepyfile(
        """
        import gc
        import weakref

        import pytest

        class Big:
            pass

        error = ValueError("Boom!")
        refs = []

        @pytest.mark.parametrize("error", [error, error], ids=["first", "second"])
        def test_it(error):
            big = Big()
            refs.append(weakref.ref(big))
            raise error

        def test_frames_released():
            gc.collect()
            assert [ref() for ref in refs] == [None, None]
        """
    )
    # In-process pytester records hook calls, including the CallInfo that owns
    # the traceback. A subprocess run is the session a user actually gets.
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(failed=2, passed=1)


def test_parametrized_exception_caught_by_raises_does_not_keep_test_frame(
    pytester: Pytester,
) -> None:
    """A passing ``pytest.raises`` still leaves ``__traceback__`` on the instance.

    Nothing the context manager stores can drop that link: it lives on the
    exception object the parametrize mark retains (#15483).
    """
    pytester.makepyfile(
        """
        import gc
        import weakref

        import pytest

        class Big:
            pass

        error = ValueError("Boom!")
        refs = []

        @pytest.mark.parametrize("error", [error, error], ids=["first", "second"])
        def test_it(error):
            big = Big()
            refs.append(weakref.ref(big))
            with pytest.raises(ValueError):
                raise error

        def test_frames_released():
            gc.collect()
            assert [ref() for ref in refs] == [None, None]
        """
    )
    result = pytester.runpytest_subprocess()
    result.assert_outcomes(passed=3)


def test_parametrize_exception_chain_is_reported_then_restored(
    pytester: Pytester,
) -> None:
    """Failure output still shows the chain, then the shared instance is restored.

    ``test_from_none`` sets ``__suppress_context__``; ``test_restored`` checks
    that the flag and the other links are back to what they were at setup.
    """
    pytester.makepyfile(
        """
        import pytest

        error = ValueError("Boom!")

        @pytest.mark.parametrize("error", [error], ids=["ctx"])
        def test_context(error):
            try:
                raise RuntimeError("ctx")
            except RuntimeError:
                raise error

        @pytest.mark.parametrize("error", [error], ids=["from-none"])
        def test_from_none(error):
            raise error from None

        def test_restored():
            assert error.__traceback__ is None
            assert error.__context__ is None
            assert error.__cause__ is None
            assert error.__suppress_context__ is False
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=2, passed=1)
    result.stdout.fnmatch_lines(
        [
            "*RuntimeError: ctx*",
            "*During handling of the above exception, another exception occurred:*",
            "*ValueError: Boom!*",
        ]
    )


def test_preexisting_parametrize_exception_links_are_restored(
    pytester: Pytester,
) -> None:
    """A cause set before the test is put back after the temporary chain is reported."""
    pytester.makepyfile(
        """
        import pytest

        cause = KeyError("original")
        error = ValueError("Boom!")
        error.__cause__ = cause

        @pytest.mark.parametrize("error", [error], ids=["cause"])
        def test_it(error):
            raise error from TypeError("temporary")

        def test_restored():
            assert error.__cause__ is cause
            assert error.__suppress_context__ is True
            assert error.__traceback__ is None
            assert error.__context__ is None
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1, passed=1)
    result.stdout.fnmatch_lines(
        [
            "*TypeError: temporary*",
            "*The above exception was the direct cause of the following exception:*",
            "*ValueError: Boom!*",
        ]
    )
