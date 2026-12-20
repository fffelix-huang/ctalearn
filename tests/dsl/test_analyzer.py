from typing import Any

import pytest
from lark.exceptions import VisitError

from ctalearn.dsl import (
    Arg,
    DslType,
    TypeCheckTransformer,
    parser,
)
from ctalearn.dsl.exceptions import DslTypeError
from tests.dsl.fixtures import schema_env


class TestAnalyzer:
    """Test suite for static type checking (TypeCheckTransformer)."""

    def test_success(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Ensure a valid AST passes type checking and returns the correct type."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        code = """
            vol = ts_zscore(close, 40 // 2);
            signal = vol * -1 + 4 / 2;
            return cs_rank(signal);
        """
        tree = parser.parse(code)
        result_type = checker.transform(tree)

        assert result_type == DslType.DATAFRAME

    def test_incorrect_return_type(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Ensure an error is raised if the final returned type is not a DataFrame."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        code = """
            vol = ts_zscore(close, 20);
            return 5; # Should raise error
        """
        tree = parser.parse(code)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(tree)

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Return type should be DataFrame" in str(exc_info.value.orig_exc)

    def test_function_argument_type_mismatch(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Ensure an error is raised if function arguments have incorrect types."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        # ts_zscore expects (DATAFRAME, INT), but gets (DATAFRAME, DATAFRAME)
        code = "return ts_zscore(close, volume);"
        tree = parser.parse(code)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(tree)

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "No matching overload for 'ts_zscore'" in str(exc_info.value.orig_exc)

    def test_undefined_variable(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Ensure an error is raised when an undefined variable is referenced."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        code = "return invalid_factor;"
        tree = parser.parse(code)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(tree)

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Unknown variable: 'invalid_factor'" in str(exc_info.value.orig_exc)

    def test_undefined_function(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Ensure an error is raised when an undefined function is called."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        code = """
            a = invalid_function(close, volume, 20);
            return a;
        """
        tree = parser.parse(code)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(tree)

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Unknown function: 'invalid_function'" in str(exc_info.value.orig_exc)

    def test_subtraction_typecheck(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """Subtraction resolves its operand types (the `sub` rule)."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        tree = parser.parse("return cs_rank(close - open);")
        assert checker.transform(tree) == DslType.DATAFRAME

    def test_float_scalar_promotes(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """A float-with-int scalar op (no DataFrame) resolves to FLOAT."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        # x = 1.0 + 2 exercises resolve_binop_type(FLOAT, INT) -> FLOAT.
        code = """
            x = 1.0 + 2;
            return cs_rank(close);
        """
        assert checker.transform(parser.parse(code)) == DslType.DATAFRAME

    def test_true_division_is_float(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """`int / int` is FLOAT (matches Python), so it can't fill an INT param."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse("return ts_zscore(close, 40 / 2);"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "No matching overload for 'ts_zscore'" in str(exc_info.value.orig_exc)

    def test_floor_division_is_int(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """`int // int` is INT, so it can fill an INT param such as a window."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        tree = parser.parse("return ts_zscore(close, 40 // 2);")
        assert checker.transform(tree) == DslType.DATAFRAME

    @pytest.mark.parametrize(
        "expr", ["close // 2", "2 // close", "4.0 // 2", "4 // 2.0"]
    )
    def test_floor_division_requires_int(
        self,
        schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]],
        expr: str,
    ) -> None:
        """`//` is defined only on int operands."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse(f"x = {expr}; return close;"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Floor division" in str(exc_info.value.orig_exc)

    def test_wrong_argument_count(
        self, schema_env: tuple[dict[str, DslType], dict[str, list[dict[str, Any]]]]
    ) -> None:
        """A call whose arity matches no overload is rejected."""
        factor_schema, func_schema = schema_env
        checker = TypeCheckTransformer(factor_schema, func_schema)

        # cs_rank expects exactly 1 argument.
        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse("return cs_rank(close, volume);"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "No matching overload for 'cs_rank'" in str(exc_info.value.orig_exc)

    def test_optional_float_arg_accepts_int(self) -> None:
        """A FLOAT parameter accepts an INT argument; optional arg may be supplied."""
        factor_schema = {"close": DslType.DATAFRAME}
        func_schema = {
            "scale": [
                {
                    "args": [Arg(DslType.DATAFRAME), Arg(DslType.FLOAT, default=0.0)],
                    "return": DslType.DATAFRAME,
                }
            ]
        }
        checker = TypeCheckTransformer(factor_schema, func_schema)

        # INT literal 5 supplied where a FLOAT is expected -> accepted.
        tree = parser.parse("return scale(close, 5);")
        assert checker.transform(tree) == DslType.DATAFRAME

    def test_optional_arg_too_many(self) -> None:
        """A call over-supplied with args matches no overload."""
        factor_schema = {"close": DslType.DATAFRAME}
        func_schema = {
            "scale": [
                {
                    "args": [Arg(DslType.DATAFRAME), Arg(DslType.FLOAT, default=0.0)],
                    "return": DslType.DATAFRAME,
                }
            ]
        }
        checker = TypeCheckTransformer(factor_schema, func_schema)

        # 3 args supplied; valid range is 1-2.
        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse("return scale(close, 1, 2);"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "No matching overload for 'scale'" in str(exc_info.value.orig_exc)

    def test_overload_dispatch_by_arg_type(self) -> None:
        """Overloads with the same name and arity dispatch by arg type."""
        factor_schema = {"close": DslType.DATAFRAME}
        func_schema = {
            "sqrt": [
                {"args": [Arg(DslType.DATAFRAME)], "return": DslType.DATAFRAME},
                {"args": [Arg(DslType.FLOAT)], "return": DslType.FLOAT},
            ]
        }
        checker = TypeCheckTransformer(factor_schema, func_schema)

        assert (
            checker.transform(parser.parse("return sqrt(close);")) == DslType.DATAFRAME
        )

        # FLOAT overload picked; final return must still be DataFrame, so wrap it.
        checker2 = TypeCheckTransformer(
            factor_schema,
            {
                **func_schema,
                "cs_rank": [
                    {"args": [Arg(DslType.DATAFRAME)], "return": DslType.DATAFRAME}
                ],
            },
        )
        tree = parser.parse(
            """
            x = sqrt(4.0);
            return cs_rank(close);
            """
        )
        assert checker2.transform(tree) == DslType.DATAFRAME

    def test_string_arg_typechecks(self) -> None:
        """String literals and string variables satisfy a STRING parameter."""
        factor_schema = {"close": DslType.DATAFRAME}
        func_schema = {
            "f": [
                {
                    "args": [Arg(DslType.DATAFRAME), Arg(DslType.STRING)],
                    "return": DslType.DATAFRAME,
                }
            ]
        }
        checker = TypeCheckTransformer(factor_schema, func_schema)

        code = """
            s = "scores";
            x = f(close, "");
            return f(x, s);
        """
        assert checker.transform(parser.parse(code)) == DslType.DATAFRAME

    @pytest.mark.parametrize(
        "param_type, arg",
        [
            (DslType.INT, '"5"'),
            (DslType.FLOAT, '"1.5"'),
            (DslType.DATAFRAME, '"close"'),
            (DslType.STRING, "5"),
            (DslType.STRING, "1.5"),
            (DslType.STRING, "close"),
        ],
    )
    def test_string_no_coercion(self, param_type: DslType, arg: str) -> None:
        """STRING matches only STRING: no coercion to or from other types."""
        factor_schema = {"close": DslType.DATAFRAME}
        func_schema = {"f": [{"args": [Arg(param_type)], "return": DslType.DATAFRAME}]}
        checker = TypeCheckTransformer(factor_schema, func_schema)

        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse(f"return f({arg});"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "No matching overload for 'f'" in str(exc_info.value.orig_exc)

    def test_host_string_factor(self) -> None:
        """A host factor declared STRING is usable as a STRING argument."""
        factor_schema = {"close": DslType.DATAFRAME, "mode": DslType.STRING}
        func_schema = {
            "f": [
                {
                    "args": [Arg(DslType.DATAFRAME), Arg(DslType.STRING)],
                    "return": DslType.DATAFRAME,
                }
            ]
        }
        checker = TypeCheckTransformer(factor_schema, func_schema)

        tree = parser.parse("return f(close, mode);")
        assert checker.transform(tree) == DslType.DATAFRAME

    def test_string_return_rejected(self) -> None:
        """A program may not return a string."""
        checker = TypeCheckTransformer({}, {})

        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse('return "a";'))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Return type should be DataFrame, got str" in str(
            exc_info.value.orig_exc
        )

    @pytest.mark.parametrize(
        "code",
        [
            'x = "a" + 1;',
            'x = close * "a";',
            's = "a"; x = s - s;',
            's = "a"; x = close / s;',
            'x = -"a";',
            's = "a"; x = -s;',
        ],
    )
    def test_string_arithmetic_rejected(self, code: str) -> None:
        """Operators are defined only for numeric/DataFrame operands."""
        checker = TypeCheckTransformer({"close": DslType.DATAFRAME}, {})

        with pytest.raises(VisitError) as exc_info:
            checker.transform(parser.parse(code + " return close;"))

        assert isinstance(exc_info.value.orig_exc, DslTypeError)
        assert "Arithmetic is not supported on str" in str(exc_info.value.orig_exc)
