create table if not exists public.flow1_error_detections (
    target_date date not null,
    region text not null check (region in ('육지', '제주')),
    horizon smallint not null check (horizon between 1 and 7),
    status text not null check (status in ('normal', 'anomaly_found')),
    result jsonb not null,
    source_generated_at timestamptz not null,
    created_at timestamptz not null default now(),
    primary key (target_date, region, horizon)
);

alter table public.flow1_error_detections enable row level security;
