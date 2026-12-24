-- Postgres schema for the car-manual chatbot backend (target: Neon).
-- No migration tool: run this once against an empty database:
--     psql "$DATABASE_URL" -f schema.sql
-- Later changes go in as hand-written ALTER statements; keep this file as the
-- current full picture. gen_random_uuid() is built in on Postgres 13+.

create table users (
  id            uuid primary key default gen_random_uuid(),
  email             text not null,                -- the app lowercases it before saving
  password_hash     text,                         -- null = no password (e.g. social-login-only account)
  email_verified_at timestamptz,                  -- null = not verified yet
  display_name      text,
  created_at        timestamptz not null default now()
);
create unique index users_email_lower_key on users (lower(email));

-- Long-lived refresh tokens. Only a hash is stored; the raw token lives with the client.
create table refresh_tokens (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null references users(id) on delete cascade,
  token_hash  text not null unique,
  expires_at  timestamptz not null,
  revoked_at  timestamptz,
  created_at  timestamptz not null default now()
);
create index on refresh_tokens (user_id);

-- A user's cars. Mileage, damage and repairs belong to the car, not to one chat.
create table vehicles (
  id                 uuid primary key default gen_random_uuid(),
  user_id            uuid not null references users(id) on delete cascade,
  make               text not null,          -- as in catalog.json, e.g. 'Mercedes-AMG'
  model              text not null,          -- e.g. 'GT'
  year               int  not null check (year between 1980 and 2100),
  trim               text,
  nickname           text,
  vin                text,
  mileage            int  check (mileage >= 0),   -- current mileage, kept in sync from events
  mileage_unit       text not null default 'km' check (mileage_unit in ('km', 'mi')),
  mileage_updated_at timestamptz,
  created_at         timestamptz not null default now(),
  deleted_at         timestamptz,                 -- soft delete so old chats keep their car
  unique (id, user_id)                            -- lets chats prove car and chat share an owner
);
create index on vehicles (user_id) where deleted_at is null;

-- One car per chat, or none (vehicle_id null = general chat).
create table chats (
  id         uuid primary key default gen_random_uuid(),
  user_id    uuid not null references users(id) on delete cascade,
  vehicle_id uuid,
  title      text,
  summary    text,                                -- rolling summary for long chats (follow-up rewriting)
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),   -- set by the app when a message is added
  foreign key (vehicle_id, user_id) references vehicles (id, user_id)
);
create index on chats (user_id, updated_at desc);

create table messages (
  id         uuid primary key default gen_random_uuid(),
  chat_id    uuid not null references chats(id) on delete cascade,
  role       text not null check (role in ('user', 'assistant')),
  content    text not null,
  created_at timestamptz not null default now(),
  -- assistant messages only:
  citations  jsonb,    -- [{chunk_id, doc_id, page, score}]
  notice     jsonb,    -- the year-mismatch notice, if one was shown
  trace      jsonb     -- vehicle used, prompt_version, model, top_k, latency, tokens
);
create index on messages (chat_id, created_at);

-- The car's memory: service history, repairs, damage, mileage updates, notes.
create table vehicle_events (
  id                uuid primary key default gen_random_uuid(),
  vehicle_id        uuid not null references vehicles(id) on delete cascade,
  kind              text not null check (kind in ('service', 'repair', 'damage', 'mileage', 'note')),
  occurred_on       date,
  mileage           int check (mileage >= 0),
  title             text not null,                 -- 'Oil change', 'Cracked windscreen'
  details           text,
  cost              numeric(10, 2),
  source_message_id uuid references messages(id) on delete set null,   -- chat message it came from
  created_at        timestamptz not null default now()
);
create index on vehicle_events (vehicle_id, occurred_on desc);
