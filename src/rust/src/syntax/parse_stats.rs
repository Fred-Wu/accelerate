//! Scalar calls implemented by the stats package itself. Keep its argument
//! defaults and diagnostics while compiling the surrounding loop and indices.
use super::{Expr, Parser, VECTOR, functions, runtime};
use extendr_api::prelude::*;

#[derive(Clone)]
pub enum StatArg {
    Constant,
    Scalar(Expr),
    Flag(Expr),
    Vector(usize),
}

#[derive(Clone)]
pub struct StatCall {
    pub template: Robj,
    pub namespace: Environment,
    pub args: Vec<StatArg>,
    pub integer: bool,
}

impl Parser<'_> {
    pub(super) fn stat_call(
        &mut self,
        call: &Robj,
        record: functions::Record,
        depth: usize,
    ) -> Option<Expr> {
        let data = record.data;
        if data.elt(2).ok()?.as_str()? != "stats" || depth > 64 {
            return None;
        }
        let namespace = data.elt(3).ok()?.as_environment()?;
        let formal = data.elt(1).ok()?.as_pairlist()?;
        let params = formal.iter().map(|(key, _)| key).collect::<Vec<_>>();
        let actual = call.as_language()?.iter().skip(1).collect::<Vec<_>>();
        self.nodes += actual.len();
        if self.nodes > crate::ir::MAX_NODES || actual.len() > params.len() {
            return None;
        }
        let mut used = vec![false; params.len()];
        for (tag, _) in &actual {
            if !tag.is_empty() {
                let j = params.iter().position(|key| key == tag)?;
                if std::mem::replace(&mut used[j], true) {
                    return None;
                }
            }
        }
        let mut args = Vec::new();
        for (tag, value) in actual {
            let param = if tag.is_empty() {
                let i = used.iter().position(|&x| !x)?;
                used[i] = true;
                params[i]
            } else {
                tag
            };
            // Keep simulation and arbitrary unevaluated code in the
            // ordinary R driver. Numeric parameters are evaluated by the JIT.
            let arg = match param {
                "simulate" if value.as_bool() == Some(false) => StatArg::Constant,
                "simulate" => return None,
                "alternative" if value.as_str().is_some() => StatArg::Constant,
                "z" if value.is_null() => StatArg::Constant,
                "sizes" | "factors" | "z" if value.is_symbol() => {
                    StatArg::Vector(self.var(&value, VECTOR)?)
                }
                "sizes" | "factors" | "z" => {
                    let (op, entries) = self.call(&value, depth + 1)?;
                    if op != "c" || entries.iter().any(|e| runtime::literal(e).is_none()) {
                        return None;
                    }
                    StatArg::Constant
                }
                _ if runtime::literal(&value).is_some() => StatArg::Constant,
                "lower.tail" | "log.p" | "log" => StatArg::Flag(self.expr(&value, depth + 1)?),
                _ => StatArg::Scalar(self.expr(&value, depth + 1)?),
            };
            args.push(arg);
        }
        let qualified = record.namespace.is_some();
        if qualified {
            self.operator(Symbol::from_string("::"));
        }
        let integer = record.name.as_str() == "nextn";
        self.calls_stats_r = true;
        runtime::Rmath::register(&mut self.rmath, record.name.as_str());
        self.stats.push((record.name, qualified));
        Some(Expr::Stat(Box::new(StatCall {
            template: call.clone(),
            namespace,
            args,
            integer,
        })))
    }
}
