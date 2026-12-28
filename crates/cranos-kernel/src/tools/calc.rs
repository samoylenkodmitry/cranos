// Arithmetic expression parser and evaluator for the `calc` tool.

use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_calc_ok_outcome_into, write_tool_arg_bracket_err_into,
};
use cranos_runtime::tool_json_hotpath::{extract_json_str_cow, parse_underscored_u64_radix};

use super::schema::{ToolOutcome, outcome_pair};

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_power()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    if self.bytes.get(self.pos + 1) == Some(&b'*') {
                        break;
                    }
                    self.pos += 1;
                    lhs *= self.parse_power()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("division by zero");
                    }
                    lhs /= rhs;
                }
                b'%' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("modulo by zero");
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, &'static str> {
        let base = self.parse_unary()?;
        match self.peek() {
            Some(b'^') => {
                self.pos += 1;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            Some(b'*') if self.bytes.get(self.pos + 1) == Some(&b'*') => {
                self.pos += 2;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            _ => Ok(base),
        }
    }

    fn parse_unary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("unclosed parenthesis");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid identifier")?;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let arg = self.parse_expr()?;
                    if self.peek() != Some(b')') {
                        return Err("unclosed function call");
                    }
                    self.pos += 1;
                    if ident.eq_ignore_ascii_case("sqrt") {
                        if arg < 0.0 {
                            return Err("sqrt of negative");
                        }
                        Ok(libm::sqrt(arg))
                    } else if ident.eq_ignore_ascii_case("abs") {
                        Ok(libm::fabs(arg))
                    } else if ident.eq_ignore_ascii_case("sin") {
                        Ok(libm::sin(arg))
                    } else if ident.eq_ignore_ascii_case("cos") {
                        Ok(libm::cos(arg))
                    } else if ident.eq_ignore_ascii_case("tan") {
                        Ok(libm::tan(arg))
                    } else if ident.eq_ignore_ascii_case("ln") || ident.eq_ignore_ascii_case("log")
                    {
                        if arg <= 0.0 {
                            return Err("log of non-positive");
                        }
                        Ok(libm::log(arg))
                    } else if ident.eq_ignore_ascii_case("log10") {
                        if arg <= 0.0 {
                            return Err("log10 of non-positive");
                        }
                        Ok(libm::log10(arg))
                    } else if ident.eq_ignore_ascii_case("log2") {
                        if arg <= 0.0 {
                            return Err("log2 of non-positive");
                        }
                        Ok(libm::log2(arg))
                    } else if ident.eq_ignore_ascii_case("exp") {
                        Ok(libm::exp(arg))
                    } else if ident.eq_ignore_ascii_case("floor") {
                        Ok(libm::floor(arg))
                    } else if ident.eq_ignore_ascii_case("ceil") {
                        Ok(libm::ceil(arg))
                    } else if ident.eq_ignore_ascii_case("round") {
                        Ok(libm::round(arg))
                    } else {
                        Err("unknown function")
                    }
                } else if ident.eq_ignore_ascii_case("pi") {
                    Ok(core::f64::consts::PI)
                } else if ident.eq_ignore_ascii_case("e") {
                    Ok(core::f64::consts::E)
                } else {
                    Err("unknown constant")
                }
            }
            Some(b'0')
                if matches!(
                    self.bytes.get(self.pos + 1),
                    Some(b'x' | b'X' | b'b' | b'B')
                ) =>
            {
                let prefix = self.bytes[self.pos + 1];
                let radix = if matches!(prefix, b'x' | b'X') { 16 } else { 2 };
                self.pos += 2;
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    let ok = if radix == 16 {
                        c.is_ascii_hexdigit() || c == b'_'
                    } else {
                        c == b'0' || c == b'1' || c == b'_'
                    };
                    if ok {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid base literal")?;
                if raw.bytes().all(|b| b == b'_') {
                    return Err("empty base literal");
                }
                let val = parse_underscored_u64_radix(raw, radix).ok_or("base literal overflow")?;
                Ok(val as f64)
            }
            Some(b) if b.is_ascii_digit() || b == b'.' => {
                let start = self.pos;
                let mut seen_dot = false;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c.is_ascii_digit() {
                        self.pos += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let slice = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid number")?;
                slice.parse::<f64>().map_err(|_| "bad float")
            }
            _ => Err("unexpected token"),
        }
    }
}

fn eval_arithmetic(expr: &str) -> Result<f64, &'static str> {
    let mut p = ExprParser::new(expr);
    let val = p.parse_expr()?;
    if p.peek().is_some() {
        return Err("trailing characters");
    }
    if !val.is_finite() {
        return Err("non-finite result");
    }
    Ok(val)
}

pub(super) fn exec_calc(resolved: String, json_payload: &str) -> ToolOutcome {
    let expr = extract_json_str_cow(json_payload, "expr")
        .or_else(|| extract_json_str_cow(json_payload, "expression"))
        .unwrap_or(Cow::Borrowed(""));
    outcome_pair(
        resolved,
        32 + expr.len(),
        32 + expr.len(),
        |display, result| match eval_arithmetic(&expr) {
            Ok(v) => write_calc_ok_outcome_into(result, display, &expr, v),
            Err(e) => write_tool_arg_bracket_err_into(display, result, "calc", &expr, e),
        },
    )
}
