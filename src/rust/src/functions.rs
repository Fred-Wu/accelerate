//! Match R arguments once, while planning an expression or loop.
use crate::{native_registry::Native, runtime};
use extendr_api::prelude::*;

// R's public argument conventions can differ from the scalar library ABI.
#[derive(Clone)]
pub enum Adjustment {
    ScaleFromRate(usize),
    Factorial,
    BesselScale,
    VectorMath { rule: VectorMath, qualified: bool },
}

// R's vector math primitives use small-argument formulas. Scalar
// bytecode operations use the underlying math library directly.
#[derive(Clone, Copy)]
pub enum VectorMath {
    Identity(f64),
    Exp,
    Cos,
}

#[derive(Clone)]
pub struct Target {
    pub reorderable: bool,
    pub scalar_only: bool,
    pub native: Native,
    pub source_order: Vec<usize>,
    pub draw_kind: Option<i32>,
    pub adjustment: Option<Adjustment>,
    pub preserve_integer: bool,
    pub arithmetic: bool,
    pub power: bool,
    pub callable: Option<usize>,
}

pub struct UserBinding {
    pub embedded: bool,
    pub name: Symbol,
    pub namespace: Option<Symbol>,
    pub function: Robj,
    pub owner: Robj,
    pub export: Robj,
    pub export_binding: Option<(Symbol, Robj)>,
    pub export_ops: Vec<Symbol>,
}

pub enum Binding {
    Base,
    Stats,
    User(UserBinding),
}

pub struct Function {
    pub target: Target,
    pub name: Symbol,
    pub qualified: bool,
    pub binding: Binding,
    primitive: bool,
    params: Vec<(String, Option<(f64, i32)>)>,
    alternative: Option<Native>,
}

pub enum Argument {
    Supplied(Robj),
    Default((f64, i32)),
}

pub enum Matching {
    Closure,
    Primitive,
    Positional,
}

// Keep each expression's source position when matching exact names before
// positional arguments. The native signature determines where its value goes.
pub fn match_arguments(
    call: &Robj,
    params: &[&str],
    matching: Matching,
) -> Option<Vec<Option<(usize, Robj)>>> {
    let mut values = vec![None; params.len()];
    let mut positional = Vec::new();
    for (i, (tag, arg)) in call.as_language()?.iter().skip(1).enumerate() {
        if tag.is_empty() || matches!(matching, Matching::Positional) {
            if positional.len() == values.len() {
                return None;
            }
            positional.push((i, arg));
        } else {
            let j = params.iter().position(|&name| name == tag)?;
            if values[j].replace((i, arg)).is_some() {
                return None;
            }
        }
    }
    let mut positional = positional.into_iter();
    for arg in &mut values {
        // In a closure call, a named but blank argument is still available
        // for positional matching. A positional blank consumes its slot.
        if arg.is_none()
            || (matches!(matching, Matching::Closure)
                && arg.as_ref().is_some_and(|(_, x)| x.is_missing_arg()))
        {
            *arg = positional.next();
        }
    }
    positional.next().is_none().then_some(values)
}

pub fn source_order(values: &[Option<(usize, Robj)>]) -> Vec<usize> {
    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by_key(|&i| values[i].as_ref().map_or(usize::MAX, |v| v.0));
    order
}

// These base functions need R's logical and integer types, or access to
// missing elements before the ordinary numeric guards run.
pub fn intrinsic(call: &Robj) -> Option<(Symbol, bool, Vec<Robj>)> {
    let mut parts = call.as_language()?.iter();
    let head = parts.next()?.1;
    let (name, qualified) = if let Some(name) = head.as_symbol() {
        (name, false)
    } else {
        let mut path = head.as_language()?.iter();
        if path.next()?.1.as_symbol()?.as_str() != "::"
            || path.next()?.1.as_symbol()?.as_str() != "base"
        {
            return None;
        }
        let name = path.next()?.1.as_symbol()?;
        if path.next().is_some() {
            return None;
        }
        (name, true)
    };
    let mut args = Vec::new();
    match name.as_str() {
        "min" | "max" => {
            let mut flag = false;
            for (tag, arg) in parts {
                if tag == "na.rm" {
                    if flag || arg.as_bool().is_none() {
                        return None;
                    }
                    flag = true;
                } else {
                    args.push(arg);
                }
            }
            if args.len() != 2 {
                return None;
            }
        }
        "xor" => {
            let (left, a) = parts.next()?;
            let (right, b) = parts.next()?;
            if parts.next().is_some() {
                return None;
            }
            args = match (left, right) {
                ("x" | "", "y" | "") => vec![a, b],
                ("y" | "", "x" | "") => vec![b, a],
                _ => return None,
            };
        }
        "is.na" | "is.nan" | "is.finite" | "is.infinite" => {
            let (tag, arg) = parts.next()?;
            if !matches!(tag, "" | "x") || parts.next().is_some() {
                return None;
            }
            args.push(arg);
        }
        _ => return None,
    }
    Some((name, qualified, args))
}

impl Function {
    // Rmath can signal a condition directly even when the result is finite.
    pub fn can_signal(&self) -> bool {
        match self.binding {
            Binding::Stats => true,
            Binding::User(_) => false,
            Binding::Base => {
                let name = self.name.as_str();
                name.ends_with("gamma")
                    || name.ends_with("factorial")
                    || name.ends_with("beta")
                    || name.ends_with("choose")
                    || name.starts_with("bessel")
            }
        }
    }

    // Match exact names first, then positional arguments. Partial or
    // duplicate names, missing required arguments and dots stay with R.
    pub fn arguments(&mut self, call: &Robj) -> Option<Vec<Argument>> {
        let params: Vec<_> = self.params.iter().map(|(name, _)| name.as_str()).collect();
        let matching = if self.target.arithmetic {
            Matching::Positional
        } else if self.primitive {
            Matching::Primitive
        } else {
            Matching::Closure
        };
        let values = match_arguments(call, &params, matching)?;
        // Eager primitives evaluate supplied expressions in source order.
        // Closures (including stats wrappers) force promises in their bodies.
        if self.primitive && !values.iter().flatten().map(|v| v.0).is_sorted() {
            self.target.source_order = source_order(&values);
        }
        let mut args: Vec<_> = values
            .into_iter()
            .zip(&self.params)
            .map(|(arg, (_, default))| {
                arg.map(|(_, x)| x)
                    .filter(|x| !x.is_missing_arg())
                    .map(Argument::Supplied)
                    .or_else(|| default.map(Argument::Default))
            })
            .collect();
        if !matches!(self.binding, Binding::User(_)) {
            self.adapt(&mut args)?;
        }
        if args.len()
            != self.target.native.args.len()
                + usize::from(self.target.draw_kind.is_some())
                + usize::from(self.target.native.finish_draw.is_some())
        {
            return None;
        }
        args.into_iter().collect()
    }

    // Choose a scalar address once per call site. In particular, ncp = 0
    // and an omitted ncp use different Rmath routines.
    fn adapt(&mut self, args: &mut Vec<Option<Argument>>) -> Option<()> {
        let supplied = |arg: &Option<Argument>| matches!(arg, Some(Argument::Supplied(_)));
        let rule = match self.name.as_str() {
            "exp" => Some(VectorMath::Exp),
            "cos" => Some(VectorMath::Cos),
            "expm1" | "log1p" => Some(VectorMath::Identity(f64::EPSILON)),
            "sin" | "asin" => Some(VectorMath::Identity((3. * f64::EPSILON).sqrt())),
            "tan" | "atan" => Some(VectorMath::Identity((1.5 * f64::EPSILON).sqrt())),
            "sinh" | "tanh" | "asinh" | "atanh" => Some(VectorMath::Identity(0.)),
            _ => None,
        };
        if let Some(rule) = rule {
            self.target.adjustment = Some(Adjustment::VectorMath {
                rule,
                qualified: self.qualified,
            });
            return Some(());
        }
        match self.name.as_str() {
            "dexp" | "pexp" | "qexp" | "rexp" => {
                self.target.adjustment = Some(Adjustment::ScaleFromRate(1));
            }
            "dgamma" | "pgamma" | "qgamma" | "rgamma" => {
                if supplied(&args[3]) {
                    if supplied(&args[2]) {
                        return None;
                    }
                    args.remove(2);
                } else {
                    args.remove(3);
                    self.target.adjustment = Some(Adjustment::ScaleFromRate(2));
                }
            }
            "dnbinom" | "pnbinom" | "qnbinom" | "rnbinom" => {
                if supplied(&args[3]) {
                    if supplied(&args[2]) {
                        return None;
                    }
                    self.target.native = self.alternative.take()?;
                    // stats returns doubles for the mu entry point.
                    if self.name.as_str() == "rnbinom" {
                        self.target.draw_kind = Some(crate::DOUBLE);
                    }
                    args.remove(2);
                } else {
                    args.remove(3);
                }
            }
            "ptukey" | "qtukey" => args[1..4].rotate_right(1),
            "factorial" | "lfactorial" => self.target.adjustment = Some(Adjustment::Factorial),
            "besselI" | "besselK" => self.target.adjustment = Some(Adjustment::BesselScale),
            _ => {
                if let Some(alt) = self.alternative.take() {
                    let index = self
                        .params
                        .iter()
                        .position(|(key, _)| key == "ncp" || key == "base")?;
                    if supplied(&args[index]) {
                        if alt.finish_draw.is_some() {
                            // Force ncp before the first draw, then df, df2 or shape2.
                            args.swap(index - 1, index);
                        }
                        self.target.native = alt;
                    } else {
                        args.remove(index);
                    }
                }
            }
        }
        Some(())
    }
}

fn native_target(ptr: &Robj) -> Option<Native> {
    if !ptr.is_external_pointer()
        || unsafe { ptr.external_ptr_tag() }.as_str() != Some(std::any::type_name::<Native>())
    {
        return None;
    }
    let native: &ExternalPtr<Native> = ptr.try_into().ok()?;
    native.try_addr().ok().cloned()
}

pub fn lookup(call: &Robj, registry: &Environment) -> Option<Function> {
    let head = call.as_language()?.iter().next()?.1;
    let (name, namespace) = if let Some(name) = head.as_symbol() {
        (name, None)
    } else if head.is_function() {
        // Standalone calls can carry an export directly in the expression.
        let aliases = registry.as_robj().get_attrib("aliases")?.as_list()?;
        let (key, _) = aliases
            .iter()
            .find(|(_, f)| unsafe { f.get() == head.get() })?;
        (Symbol::from_string(key), None)
    } else {
        let mut parts = head.as_language()?.iter();
        if parts.next()?.1.as_symbol()?.as_str() != "::" {
            return None;
        }
        let pkg = parts.next()?.1.as_symbol()?;
        let name = parts.next()?.1.as_symbol()?;
        if parts.next().is_some() {
            return None;
        }
        (name, Some(pkg))
    };
    let key = match &namespace {
        Some(pkg) => Symbol::from_string(format!("{}::{}", pkg.as_str(), name.as_str())),
        None => name.clone(),
    };
    let record = runtime::registered(&key, registry)?.as_list()?;
    let embedded = head.is_function();
    let qualified = namespace.is_some();
    let native = native_target(&record.elt(0).ok()?)?;
    let params = record.elt(1).ok()?.as_pairlist()?;
    let params = params
        .iter()
        .map(|(key, value)| (key.to_owned(), runtime::numeric_constant(&value)))
        .collect();
    let package = record.elt(2).ok()?;
    let mut alternative = None;
    let mut primitive = false;
    let binding = if let Some(pkg) = package.as_str() {
        primitive = record.elt(4).ok()?.as_bool()?;
        alternative = native_target(&record.elt(3).ok()?);
        if namespace.is_some_and(|p| p.as_str() != pkg) {
            return None;
        }
        if pkg == "stats" {
            Binding::Stats
        } else {
            Binding::Base
        }
    } else {
        let export = record.elt(5).ok()?.as_list()?;
        let export_ops = export
            .elt(3)
            .ok()?
            .as_list()?
            .values()
            .map(|op| op.as_symbol())
            .collect::<Option<Vec<_>>>()?;
        let name_binding = export.elt(1).ok()?;
        let export_binding = if name_binding.is_null() {
            None
        } else {
            Some((name_binding.as_symbol()?, export.elt(2).ok()?))
        };
        Binding::User(UserBinding {
            embedded,
            name: name.clone(),
            namespace,
            function: record.elt(3).ok()?,
            owner: record.elt(4).ok()?,
            export: export.elt(0).ok()?,
            export_binding,
            export_ops,
        })
    };
    let draw_kind = if matches!(binding, Binding::Stats) && name.as_str().starts_with('r') {
        Some(match name.as_str() {
            "rbinom" | "rpois" | "rnbinom" | "rgeom" | "rhyper" | "rwilcox" | "rsignrank" => {
                crate::INTEGER
            }
            _ => crate::DOUBLE,
        })
    } else {
        None
    };
    Some(Function {
        primitive,
        target: Target {
            native,
            reorderable: !matches!(binding, Binding::User(_)) && draw_kind.is_none(),
            scalar_only: matches!(binding, Binding::User(_)),
            source_order: Vec::new(),
            draw_kind,
            adjustment: None,
            callable: None,
            power: matches!(binding, Binding::Base) && name.as_str() == "^",
            arithmetic: matches!(binding, Binding::Base)
                && matches!(name.as_str(), "^" | "%%" | "%/%"),
            preserve_integer: matches!(binding, Binding::Base)
                && matches!(name.as_str(), "%%" | "%/%"),
        },
        name,
        qualified,
        binding,
        params,
        alternative,
    })
}
