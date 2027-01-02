use super::{
    CALLABLE, FILLS, INDEX, READ_ELEMENTS, SEQUENCE_INPUT, VECTOR, WRITE, closure, functions,
    runtime,
};
use extendr_api::prelude::*;
mod inline;
mod scalar;
pub use scalar::{Scalar, parse_scalar};

use crate::ir::{Dimension, Expr, Op, Sequence, Stmt};

pub struct Program {
    pub body: Stmt,
    pub possible_inputs: u64,
    pub required_inputs: u64,
    pub vars: Vec<Symbol>,
    pub ops: Vec<Symbol>,
    pub stats: Vec<(Symbol, bool)>,
    pub rmath: Option<runtime::Rmath>,
    pub users: Vec<functions::UserBinding>,
    pub helper: Option<closure::Site>,
    pub scalar: Option<Scalar>,
    pub roles: Vec<u8>,
    pub dimension_reads: u64,
    pub typed_reuse: bool,
    pub missing_constant: bool,
}

impl Program {
    pub fn writes(&self, name: &Symbol) -> bool {
        self.vars
            .iter()
            .zip(&self.roles)
            .any(|(var, role)| role & WRITE != 0 && var == name)
    }

    pub fn draws(&self) -> bool {
        self.rmath.as_ref().is_some_and(|math| math.draws)
    }
}

struct Parser<'a> {
    registry: &'a Environment,
    scope: Option<Environment>,
    calls: Vec<inline::Call>,
    users: Vec<functions::UserBinding>,
    vars: Vec<Symbol>,
    ops: Vec<Symbol>,
    stats: Vec<(Symbol, bool)>,
    rmath: Option<runtime::Rmath>,
    allow_helper: bool,
    helper: Option<closure::Site>,
    roles: Vec<u8>,
    nodes: usize,
    temporaries: usize,
    formals: usize,
    measured: u64,
    dimension_reads: u64,
    missing_constant: bool,
    active_indices: u64,
    reused_indices: u64,
    typed_indices: u64,
}

const SCALAR: u8 = 64;

impl<'a> Parser<'a> {
    fn new(registry: &'a Environment, allow_helper: bool) -> Self {
        Self {
            nodes: 1,
            temporaries: 0,
            scope: None,
            calls: Vec::new(),
            formals: 0,
            measured: 0,
            dimension_reads: 0,
            missing_constant: false,
            active_indices: 0,
            reused_indices: 0,
            typed_indices: 0,
            registry,
            vars: Vec::new(),
            ops: Vec::new(),
            stats: Vec::new(),
            rmath: None,
            allow_helper,
            helper: None,
            users: Vec::new(),
            roles: Vec::new(),
        }
    }

    fn finish(mut self, body: Stmt, scalar: Option<Scalar>) -> Program {
        for r in &mut self.roles {
            *r &= !SCALAR;
        }
        Program {
            scalar,
            possible_inputs: body.live_in(0, false),
            required_inputs: body.live_in(0, true),
            body,
            vars: self.vars,
            roles: self.roles,
            dimension_reads: self.dimension_reads,
            missing_constant: self.missing_constant,
            typed_reuse: self.reused_indices & self.typed_indices != 0,
            ops: self.ops,
            stats: self.stats,
            rmath: self.rmath,
            users: self.users,
            helper: self.helper,
        }
    }

    fn operator(&mut self, sym: Symbol) {
        if !self.ops.contains(&sym) {
            self.ops.push(sym);
        }
    }

    // Walk unevaluated calls via extendr. Retain R's original symbols so
    // lookup uses the same identities as the source expression.
    fn call(&mut self, x: &Robj, depth: usize) -> Option<(String, Vec<Robj>)> {
        if depth > 64 {
            return None;
        }
        let mut call = x.as_language()?.iter();
        let op = call.next()?.1.as_symbol()?;
        let name = op.as_str().to_owned();
        self.operator(op);
        let mut args = Vec::new();
        for (tag, arg) in call {
            self.nodes += 1;
            if self.nodes > crate::ir::MAX_NODES || !tag.is_empty() {
                return None;
            }
            args.push(arg);
        }
        Some((name, args))
    }

    fn sequence(&mut self, x: &Robj, depth: usize) -> Option<Sequence> {
        if x.is_symbol() {
            return Some(Sequence::Elements(self.var(x, VECTOR | READ_ELEMENTS)?));
        }
        let head = x.as_language()?.iter().next()?.1.as_symbol()?;
        if matches!(head.as_str(), "seq" | "seq.int") {
            let seq_int = head.as_str() == "seq.int";
            self.operator(head);
            let args = functions::match_arguments(
                x,
                &["from", "to", "by"],
                functions::Matching::Primitive,
            )?;
            self.nodes += args.iter().flatten().count();
            if depth > 64 || self.nodes > crate::ir::MAX_NODES {
                return None;
            }
            let mut order: [usize; 3] = functions::source_order(&args).try_into().ok()?;
            if !seq_int {
                // seq dispatch forces the first supplied argument. seq.default
                // then reads the remaining arguments in formal order.
                order[1..].sort_unstable();
                for name in ["seq.default", "seq.numeric", "seq.integer"] {
                    self.operator(Symbol::from_string(name));
                }
            }
            return Some(Sequence::Seq {
                from: self.expr(&args[0].as_ref()?.1, depth + 1)?,
                to: self.expr(&args[1].as_ref()?.1, depth + 1)?,
                by: match &args[2] {
                    Some((_, by)) => Some(self.expr(by, depth + 1)?),
                    None => None,
                },
                seq_int,
                order,
            });
        }
        let (op, args) = self.call(x, depth)?;
        let depth = depth + 1;
        Some(match (op.as_str(), args.as_slice()) {
            ("seq_along", [arg]) => {
                Sequence::Count(Expr::Size(Dimension::Length, self.var(arg, VECTOR)?))
            }
            ("seq_len", [n]) => Sequence::Count(self.expr(n, depth)?),
            (":", [from, to]) => Sequence::Range(self.expr(from, depth)?, self.expr(to, depth)?),
            _ => return None,
        })
    }

    fn var(&mut self, x: &Robj, role: u8) -> Option<usize> {
        let sym = x.as_symbol()?;
        if sym.as_str().is_empty() || sym.as_str().starts_with("..") {
            return None;
        }
        let id = match self.vars.iter().position(|s| *s == sym) {
            Some(id) => id,
            None => {
                if self.vars.len() == 64 {
                    return None;
                }
                self.vars.push(sym);
                self.roles.push(0);
                self.vars.len() - 1
            }
        };
        let prev = &mut self.roles[id];
        if ((*prev | role) & CALLABLE != 0 && *prev != 0 && *prev != role)
            || (role & INDEX != 0 && *prev != 0 && *prev & INDEX == 0)
            || (*prev & INDEX != 0 && role != SCALAR && role & INDEX == 0)
            || ((*prev | role) & SCALAR != 0 && (*prev | role) & VECTOR != 0)
        {
            return None;
        }
        if *prev & role & INDEX != 0 {
            self.reused_indices |= 1 << id;
        }
        *prev |= role;
        Some(id)
    }

    fn element(&mut self, args: &[Robj], role: u8, depth: usize) -> Option<(usize, Vec<Expr>)> {
        if !(2..=3).contains(&args.len()) {
            return None;
        }
        let id = self.var(&args[0], VECTOR | role)?;
        let indices = args[1..]
            .iter()
            .map(|x| self.expr(x, depth + 1))
            .collect::<Option<_>>()?;
        Some((id, indices))
    }

    fn constant(&mut self, (value, kind): (f64, i32)) -> Expr {
        self.missing_constant |= value.is_nan();
        Expr::Literal(value, kind)
    }

    fn expr(&mut self, x: &Robj, depth: usize) -> Option<Expr> {
        if x.is_symbol() {
            return Some(Expr::Scalar(self.var(x, SCALAR)?));
        }
        if !x.is_language() {
            return Some(self.constant(runtime::numeric_constant(x)?));
        }
        if let Some(mut function) = functions::lookup(x, self.registry) {
            let args = function.arguments(x)?;
            let magnitude = matches!(function.binding, functions::Binding::Base)
                && function.name.as_str() == "abs";
            self.nodes += args.len();
            if depth > 64 || self.nodes > crate::ir::MAX_NODES {
                return None;
            }
            if function.qualified {
                self.operator(Symbol::from_string("::"));
            }
            if function.can_signal() {
                runtime::Rmath::register(&mut self.rmath, function.name.as_str());
            }
            match function.binding {
                functions::Binding::Stats => {
                    let binding = (function.name, function.qualified);
                    if !self.stats.contains(&binding) {
                        self.stats.push(binding);
                    }
                }
                functions::Binding::User(binding) => {
                    // Loop-free calls check their lexical binding before running.
                    // Only a loop can consume a delayed function argument.
                    if self.scope.is_none() && !function.qualified && !binding.embedded {
                        function.target.callable =
                            Some(self.var(binding.name.as_robj(), CALLABLE)?);
                    }
                    self.users.push(binding);
                }
                functions::Binding::Base if !function.qualified => self.operator(function.name),
                _ => {}
            }
            let mut args: Vec<Expr> = args
                .into_iter()
                .map(|arg| match arg {
                    functions::Argument::Supplied(value) => self.expr(&value, depth + 1),
                    functions::Argument::Default(value) => Some(self.constant(value)),
                })
                .collect::<Option<_>>()?;
            // Keep the usual operator and argument checks. Only the base
            // primitive can use the same sign-bit operation as SIMD.
            if magnitude && args.len() == 1 {
                return Some(Expr::Unary(Op::Abs, Box::new(args.pop()?)));
            }
            return Some(Expr::Call(Box::new(function.target), args));
        }
        if let Some((name, qualified, args)) = functions::intrinsic(x) {
            self.nodes += args.len();
            if depth > 64 || self.nodes > crate::ir::MAX_NODES {
                return None;
            }
            let op = Op::parse(name.as_str())?;
            self.operator(if qualified {
                Symbol::from_string("::")
            } else {
                name
            });
            let a = Box::new(self.expr(&args[0], depth + 1)?);
            return Some(if let Some(b) = args.get(1) {
                Expr::Binary(op, a, Box::new(self.expr(b, depth + 1)?))
            } else {
                Expr::Unary(op, a)
            });
        }
        if self.scope.is_some()
            && let Some(name) = x.as_language()?.values().next()?.as_symbol()
            && !matches!(name.as_str(), "(" | "[" | "length" | "nrow" | "ncol")
            && Op::parse(name.as_str()).is_none()
        {
            return self.inline_call(x, name, depth);
        }
        let op_count = self.ops.len();
        let (op, args) = self.call(x, depth)?;
        let depth = depth + 1;
        Some(match (op.as_str(), args.as_slice()) {
            ("(", [arg]) => self.expr(arg, depth)?,
            ("[", _) => {
                let (id, indices) = self.element(&args, READ_ELEMENTS, depth)?;
                Expr::Element(id, indices)
            }
            ("length" | "nrow" | "ncol", [arg]) => {
                let id = if self.formals == 0 {
                    self.var(arg, VECTOR)?
                } else {
                    // A function argument can supply both its original dimensions
                    // and the current element in the same expression.
                    let id = self.var(arg, SCALAR)?;
                    if id >= self.formals {
                        return None;
                    }
                    self.measured |= 1 << id;
                    id
                };
                if op != "length" {
                    self.dimension_reads |= 1 << id;
                }
                Expr::Size(
                    match op.as_str() {
                        "length" => Dimension::Length,
                        "nrow" => Dimension::Rows,
                        _ => Dimension::Columns,
                    },
                    id,
                )
            }
            ("+" | "-" | "!", [arg]) => {
                Expr::Unary(Op::parse(&op)?, Box::new(self.expr(arg, depth)?))
            }
            (
                "+" | "-" | "*" | "/" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&" | "|" | "&&"
                | "||",
                [a, b],
            ) => Expr::Binary(
                Op::parse(&op)?,
                Box::new(self.expr(a, depth)?),
                Box::new(self.expr(b, depth)?),
            ),
            _ if self.allow_helper
                && !args.is_empty()
                && !matches!(op.as_str(), "seq" | "seq.int") =>
            {
                // The closure is looked up at invocation time, separately
                // from the loop's unmasked base operators.
                self.ops.truncate(op_count);
                let name = x.as_language()?.iter().next()?.1;
                let id = self.var(&name, CALLABLE)?;
                self.allow_helper = false;
                let args = args
                    .iter()
                    .map(|a| self.expr(a, depth))
                    .collect::<Option<Vec<_>>>()?;
                self.helper = Some(closure::Site::new(id, &args));
                Expr::Helper(id, args)
            }
            _ => return None,
        })
    }

    fn statement(&mut self, x: &Robj, depth: usize) -> Option<Stmt> {
        let (op, args) = self.call(x, depth)?;
        let depth = depth + 1;
        Some(match (op.as_str(), args.as_slice()) {
            ("{", _) => {
                // Nested braces share one R scope and statement order.
                let mut body = Vec::with_capacity(args.len());
                for arg in args {
                    match self.statement(&arg, depth)? {
                        Stmt::Block(items) => body.extend(items),
                        item => body.push(item),
                    }
                }
                Stmt::Block(body)
            }
            ("<-" | "=", [lhs, rhs]) => {
                let (id, indices) = if lhs.is_symbol() {
                    (self.var(lhs, SCALAR | WRITE)?, Vec::new())
                } else {
                    let (op, subs) = self.call(lhs, depth)?;
                    if op != "[" {
                        return None;
                    }
                    self.operator(Symbol::from_string("[<-"));
                    self.element(&subs, WRITE, depth)?
                };
                // A conditional RHS selects one value before evaluating the
                // replacement indices. Lower it to the same two definitions
                // as an if with an assignment in each arm.
                if rhs
                    .as_language()
                    .and_then(|call| call.values().next()?.as_symbol())
                    .is_some_and(|name| name.as_str() == "if")
                {
                    let (_, branches) = self.call(rhs, depth)?;
                    let [test, yes, no] = branches.as_slice() else {
                        return None;
                    };
                    Stmt::If(
                        self.expr(test, depth + 1)?,
                        Box::new(Stmt::Set(id, indices.clone(), self.expr(yes, depth + 1)?)),
                        Some(Box::new(Stmt::Set(id, indices, self.expr(no, depth + 1)?))),
                    )
                } else {
                    Stmt::Set(id, indices, self.expr(rhs, depth)?)
                }
            }
            ("if", [test, yes] | [test, yes, _]) => Stmt::If(
                self.expr(test, depth)?,
                Box::new(self.statement(yes, depth)?),
                if let Some(no) = args.get(2) {
                    Some(Box::new(self.statement(no, depth)?))
                } else {
                    None
                },
            ),
            ("for", [index, seq, body]) => {
                let id = self.var(index, INDEX | SCALAR | WRITE)?;
                // Successive loops can define the same R binding. A nested
                // redefinition would invalidate the active induction variable.
                let bit = 1 << id;
                if self.active_indices & bit != 0 {
                    return None;
                }
                self.active_indices |= bit;
                let seq = self.sequence(seq, depth)?;
                if matches!(
                    seq,
                    Sequence::Elements(_) | Sequence::Seq { by: Some(_), .. }
                ) {
                    self.typed_indices |= bit;
                }
                let body = self.statement(body, depth)?;
                self.active_indices &= !bit;
                Stmt::For(id, seq, Box::new(body))
            }
            ("while", [test, body]) => Stmt::While(
                Some(self.expr(test, depth)?),
                Box::new(self.statement(body, depth)?),
            ),
            ("repeat", [body]) => Stmt::While(None, Box::new(self.statement(body, depth)?)),
            ("break", []) => Stmt::Break,
            ("next", []) => Stmt::Next,
            _ => return None,
        })
    }
}

pub fn parse(x: &Robj, registry: &Environment, allow_helper: bool) -> Option<Program> {
    let mut parser = Parser::new(registry, allow_helper);
    let body = parser.statement(x, 0)?;
    if allow_helper {
        parser.helper.as_ref()?;
        if !parser.users.is_empty() || parser.rmath.as_ref().is_some_and(|m| m.draws) {
            return None;
        }
        // A scalar helper can introduce Rmath calls at loop entry.
        runtime::Rmath::protect(&mut parser.rmath);
    }
    if parser.vars.is_empty() || !matches!(body, Stmt::For(..) | Stmt::While(..)) {
        return None;
    }
    // Only force a simple input of the outer sequence. Expressions in
    // nested loops may never be reached.
    if let Stmt::For(_, sequence, _) = &body {
        let input = match sequence {
            Sequence::Elements(id) => Some(*id),
            // seq and seq.int can take arguments in any named order.
            // Leave evaluation to R if any argument needs user code.
            Sequence::Seq { .. } => None,
            Sequence::Count(e) | Sequence::Range(Expr::Literal(..), e) | Sequence::Range(e, _) => {
                match e {
                    Expr::Size(_, id) | Expr::Scalar(id) => Some(*id),
                    _ => None,
                }
            }
        };
        if let Some(id) = input {
            parser.roles[id] |= SEQUENCE_INPUT;
        }
    }
    // An unconditional y[i] store covers the sequence. Check the actual
    // length at invocation time, since the same plan serves different sizes.
    if let Stmt::For(
        index,
        Sequence::Count(bound) | Sequence::Range(Expr::Literal(1.0, _), bound),
        statements,
    ) = &body
        && (matches!(bound, Expr::Size(Dimension::Length, _)) || matches!(bound, Expr::Scalar(_)))
        && !parser
            .ops
            .iter()
            .any(|op| matches!(op.as_str(), "break" | "next"))
    {
        let body = crate::ir::statements(statements);
        let fills = complete_writes(*index, body).unwrap_or_default();
        for stmt in body {
            if let Stmt::Set(id, indices, _) = stmt
                && matches!(indices.as_slice(), [Expr::Scalar(i)] if i == index)
                && (parser.roles[*id] & READ_ELEMENTS == 0 || fills & (1 << id) != 0)
            {
                parser.roles[*id] |= FILLS;
            }
        }
    }
    Some(parser.finish(body, None))
}

// An initially unread destination can supply subsequent statements in
// a fused pass. Require every access, including reads of other bindings,
// to use the bare counter. This excludes hidden reads in subscripts.
fn complete_writes(counter: usize, body: &[Stmt]) -> Option<u64> {
    let current = |at: &[Expr]| matches!(at,[Expr::Scalar(i)] if *i==counter);
    let mut writes = 0u64;
    let mut reads = 0u64;
    for stmt in body {
        let Stmt::Set(id, at, x) = stmt else {
            return None;
        };
        if !current(at) || *id == counter {
            return None;
        }
        crate::ir::arithmetic(x, Some(&mut 0), &mut |slot, indices| {
            if writes & (1 << slot) == 0 {
                reads |= 1 << slot;
            }
            current(indices) || indices.is_empty()
        })?;
        writes |= 1 << id;
    }
    Some(writes & !reads)
}
