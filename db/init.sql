-- Demo schema + seed data for the no-code AI agent project.
-- All data is fictional. Read-only queries only (see CLAUDE.md guardrails).

DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT NOT NULL
);

CREATE TABLE products (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    price NUMERIC(10,2) NOT NULL,
    category TEXT NOT NULL
);

CREATE TABLE orders (
    id SERIAL PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),
    product_id INTEGER REFERENCES products(id),
    quantity INTEGER NOT NULL,
    order_date DATE NOT NULL
);

-- Customers (15)
INSERT INTO customers (name, country) VALUES
('Anna Novak', 'Czech Republic'),
('Tomas Svoboda', 'Czech Republic'),
('Marie Dvorak', 'Czech Republic'),
('Peter Kovac', 'Slovakia'),
('Julia Muller', 'Germany'),
('Hans Becker', 'Germany'),
('Sophie Laurent', 'France'),
('Pierre Moreau', 'France'),
('Emma Wilson', 'United Kingdom'),
('James Taylor', 'United Kingdom'),
('Laura Rossi', 'Italy'),
('Marco Bianchi', 'Italy'),
('Elena Popescu', 'Romania'),
('Jan Kowalski', 'Poland'),
('Katarzyna Wojcik', 'Poland');

-- Products (15)
INSERT INTO products (name, price, category) VALUES
('Wireless Mouse', 19.99, 'Electronics'),
('Mechanical Keyboard', 79.99, 'Electronics'),
('27" Monitor', 249.00, 'Electronics'),
('USB-C Hub', 34.50, 'Electronics'),
('Noise Cancelling Headphones', 149.90, 'Electronics'),
('Office Chair', 189.00, 'Furniture'),
('Standing Desk', 399.00, 'Furniture'),
('Desk Lamp', 29.90, 'Furniture'),
('Bookshelf', 120.00, 'Furniture'),
('Notebook Set', 9.99, 'Stationery'),
('Fountain Pen', 24.90, 'Stationery'),
('Sticky Notes Pack', 4.50, 'Stationery'),
('Coffee Mug', 12.00, 'Kitchen'),
('Espresso Machine', 329.00, 'Kitchen'),
('Water Bottle', 15.90, 'Kitchen');

-- Orders (20)
INSERT INTO orders (customer_id, product_id, quantity, order_date) VALUES
(1, 3, 1, '2026-01-05'),
(1, 1, 2, '2026-01-05'),
(2, 7, 1, '2026-01-10'),
(3, 10, 5, '2026-01-12'),
(4, 5, 1, '2026-01-15'),
(5, 6, 1, '2026-01-18'),
(6, 2, 1, '2026-01-20'),
(7, 14, 1, '2026-01-22'),
(8, 9, 1, '2026-01-25'),
(9, 3, 2, '2026-01-28'),
(10, 11, 3, '2026-02-01'),
(11, 4, 1, '2026-02-03'),
(12, 15, 2, '2026-02-05'),
(13, 8, 1, '2026-02-08'),
(14, 13, 4, '2026-02-10'),
(15, 12, 6, '2026-02-11'),
(1, 5, 1, '2026-02-14'),
(2, 3, 1, '2026-02-16'),
(3, 14, 1, '2026-02-18'),
(9, 7, 1, '2026-02-20');
