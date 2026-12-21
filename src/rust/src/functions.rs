//! Match R arguments once, while planning the loop.
use crate::{native_registry::Native, runtime};
use extendr_api::prelude::*;

// R's interpreter uses small-argument approximations for some elementary
// functions. Its byte compiler can instead use the system result.
#[derive(Clone, Copy)]
pub enum NearZero {
    Identity(f64),
    Exp,
    Cos,
}

fn near_zero(name: &str) -> Option<NearZero> {
    use NearZero::*;
    const EPS: f64 = f64::EPSILON;
    Some(match name {
        "exp" => Exp,
        "cos" => Cos,
        "log1p" | "expm1" => Identity(EPS),
        "sin" | "asin" => Identity((3. * EPS).sqrt()),
        "tan" | "atan" => Identity((1.5 * EPS).sqrt()),
        "sinh" | "asinh" | "tanh" | "atanh" => Identity(0.),
        _ => return None,
    })
}

// R's public argument conventions can differ from the scalar library ABI.
pub enum Adjustment {
    ScaleFromRate(usize),
    Factorial,
    BesselScale,
}

pub struct Target {
    pub native: Native,
    pub draw_kind: Option<i32>,
    pub adjustment: Option<Adjustment>,
    pub rounding: Option<NearZero>,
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
    params: Vec<(String, Option<f64>)>,
    alternative: Option<Native>,
}

pub enum Argument {
    Supplied(Robj),
    Default(f64),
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
        let mut values = vec![None; self.params.len()];
        let mut positional = Vec::new();
        for (i, (tag, arg)) in call.as_language()?.iter().skip(1).enumerate() {
            if i >= values.len() {
                return None;
            }
            if tag.is_empty()
                || (matches!(self.binding, Binding::Base)
                    && matches!(self.name.as_str(), "^" | "%%" | "%/%"))
            {
                positional.push(arg);
            } else {
                let j = self.params.iter().position(|(name, _)| *name == tag)?;
                if values[j].replace(arg).is_some() {
                    return None;
                }
            }
        }
        let mut positional = positional.into_iter();
        for arg in &mut values {
            *arg = arg
                .take()
                .or_else(|| positional.next())
                .filter(|x| !x.is_missing_arg());
        }
        let mut args: Vec<_> = values
            .into_iter()
            .zip(&self.params)
            .map(|(arg, (_, default))| {
                arg.map(Argument::Supplied)
                    .or_else(|| default.map(Argument::Default))
            })
            .collect();
        if !matches!(self.binding, Binding::User(_)) {
            self.adapt(&mut args)?;
        }
        if args.len()
            != self.target.native.args.len() + usize::from(self.target.draw_kind.is_some())
        {
            return None;
        }
        args.into_iter().collect()
    }

    // Choose a scalar address once per call site. In particular, ncp = 0
    // and an omitted ncp use different Rmath routines.
    fn adapt(&mut self, args: &mut Vec<Option<Argument>>) -> Option<()> {
        let supplied = |arg: &Option<Argument>| matches!(arg, Some(Argument::Supplied(_)));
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

pub struct Record {
    pub name: Symbol,
    pub namespace: Option<Symbol>,
    pub data: List,
    embedded: bool,
}

pub fn lookup(call: &Robj, registry: &Environment) -> Option<Record> {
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
    let data = runtime::registered(&key, registry)?.as_list()?;
    Some(Record {
        name,
        namespace,
        data,
        embedded: head.is_function(),
    })
}

pub fn resolve(record: Record) -> Option<Function> {
    let Record {
        name,
        namespace,
        data: record,
        embedded,
    } = record;
    let qualified = namespace.is_some();
    let native = native_target(&record.elt(0).ok()?)?;
    let params = record.elt(1).ok()?.as_pairlist()?;
    let params = params
        .iter()
        .map(|(key, value)| (key.to_owned(), runtime::literal(&value).map(|(x, _)| x)))
        .collect();
    let package = record.elt(2).ok()?;
    let mut alternative = None;
    let (binding, rounding) = if let Some(pkg) = package.as_str() {
        alternative = native_target(&record.elt(3).ok()?);
        if namespace.is_some_and(|p| p.as_str() != pkg) {
            return None;
        }
        let binding = if pkg == "stats" {
            Binding::Stats
        } else {
            Binding::Base
        };
        (binding, near_zero(name.as_str()))
    } else {
        let user = UserBinding {
            embedded,
            name: name.clone(),
            namespace,
            function: record.elt(3).ok()?,
            owner: record.elt(4).ok()?,
            export: record.elt(5).ok()?,
        };
        (Binding::User(user), None)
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
        target: Target {
            native,
            draw_kind,
            adjustment: None,
            callable: None,
            rounding,
            power: matches!(binding, Binding::Base) && name.as_str() == "^",
            arithmetic: matches!(binding, Binding::Base)
                && matches!(name.as_str(), "^" | "%%" | "%/%"),
            preserve_integer: matches!(binding, Binding::Base)
                && matches!(name.as_str(), "abs" | "%%" | "%/%"),
        },
        name,
        qualified,
        binding,
        params,
        alternative,
    })
}
