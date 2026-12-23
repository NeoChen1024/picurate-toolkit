# syntax=docker/dockerfile:1

FROM rust:1-alpine AS builder
RUN apk add --no-cache musl-dev gcc binutils

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY .cargo ./.cargo
COPY src ./src

# Static musl binary targeting x86-64-v3 (AVX2 + FMA baseline, runtime AVX-VNNI / AVX512 dispatch).
# Pass --target explicitly so target-specific RUSTFLAGS (+crt-static) do not apply to host proc-macros.
ENV CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-cpu=x86-64-v3 -C target-feature=+crt-static"
RUN cargo build --release --locked --target x86_64-unknown-linux-musl --bin picurate-cpu \
    && strip target/x86_64-unknown-linux-musl/release/picurate-cpu \
    && (! ldd target/x86_64-unknown-linux-musl/release/picurate-cpu 2>&1 | grep -q '=>')

FROM alpine:3.21 AS runtime
RUN adduser -D -u 10001 -H picurate
COPY --from=builder /src/target/x86_64-unknown-linux-musl/release/picurate-cpu /usr/local/bin/picurate-cpu

USER picurate
WORKDIR /models
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8000/health >/dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/picurate-cpu"]
CMD ["serve", "--help"]
