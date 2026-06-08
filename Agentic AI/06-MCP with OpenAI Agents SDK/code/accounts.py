# accounts.py — The main business logic for managing a stock trading account
#
# Think of this like a bank account that can also buy and sell stocks.
# It keeps track of: how much cash you have, what stocks you own,
# and every trade you've ever made.

# --- IMPORTS ---
# These are libraries (pre-written code) that we use in this file.

from pydantic import BaseModel
# Pydantic is a library that helps us define data structures (like a form template).
# BaseModel means "this class has fields that are automatically validated."
# If you try to put a string where a number should be, Pydantic will catch it.

import json
# json lets us convert Python dictionaries/objects into JSON strings and back.
# JSON is a text format that looks like: {"name": "Mo", "balance": 10000}
# It's useful for saving data to files or databases.

from dotenv import load_dotenv
# load_dotenv reads a file called ".env" in your project folder.
# That file contains secret keys (like API passwords) that you don't
# want to hard-code in your source code.

from datetime import datetime
# datetime gives us the current date and time.
# We use it to timestamp when each trade happened.

from market import get_share_price
# This is OUR module (market.py in this same folder).
# It fetches the current price of a stock (e.g., what's AMZN worth right now?).

from database import write_account, read_account, write_log
# This is OUR module (database.py in this same folder).
# It saves/loads account data to/from a SQLite database file.

load_dotenv(override=True)
# Actually read the .env file now. "override=True" means if a variable
# already exists in the system, replace it with the .env version.

INITIAL_BALANCE = 10_000.0
# Every new account starts with $10,000 of fake cash.
# The underscore is just for readability (10_000 = 10000).

SPREAD = 0.002
# "Spread" simulates real stock market costs.
# When you BUY, you pay 0.2% MORE than the listed price.
# When you SELL, you get 0.2% LESS than the listed price.
# This is how brokers/exchanges make money in real life.


class Transaction(BaseModel):
    """
    A Transaction records one buy or sell event.
    Think of it like a receipt for a stock trade.
    """
    symbol: str       # The stock ticker, e.g., "AMZN" for Amazon, "AAPL" for Apple
    quantity: int     # How many shares were traded (negative number = sold)
    price: float      # Price per share at the time of the trade
    timestamp: str    # When the trade happened (e.g., "2025-06-08 14:30:00")
    rationale: str    # WHY the trade was made (the AI agent explains its reasoning)

    def total(self) -> float:
        """
        Calculate total cost of this trade.
        Example: bought 3 shares at $150 each → total = 450
        """
        return self.quantity * self.price

    def __repr__(self):
        """
        __repr__ defines what Python prints when you type a Transaction in the console.
        Example output: "3 shares of AMZN at 150.0 each."
        """
        return f"{abs(self.quantity)} shares of {self.symbol} at {self.price} each."


class Account(BaseModel):
    """
    The main Account class — represents one person's trading account.
    
    It holds:
    - Their name
    - Their cash balance (money available to buy stocks)
    - Their strategy (a text description of their investment approach)
    - Their holdings (which stocks they own and how many shares)
    - Their transaction history (every trade they've ever made)
    - A time series of portfolio values (for tracking performance over time)
    """
    name: str                                           # Account owner's name
    balance: float                                      # Cash available (starts at $10,000)
    strategy: str                                       # Investment strategy description
    holdings: dict[str, int]                            # {"AMZN": 6, "AAPL": 10} = stocks owned
    transactions: list[Transaction]                     # List of all past trades
    portfolio_value_time_series: list[tuple[str, float]]  # [(timestamp, total_value), ...]

    @classmethod
    def get(cls, name: str):
        """
        Load an account from the database. If it doesn't exist, create a new one.
        
        @classmethod means you call it as Account.get("Mo") instead of needing
        an Account object first. It's like a factory that builds Account objects.
        
        'cls' refers to the Account class itself (like 'self' refers to an instance).
        """
        fields = read_account(name.lower())  # Look up in database (always lowercase)
        if not fields:
            # Account doesn't exist yet — create default values
            fields = {
                "name": name.lower(),
                "balance": INITIAL_BALANCE,       # Start with $10k
                "strategy": "",                   # No strategy yet
                "holdings": {},                   # No stocks owned yet
                "transactions": [],               # No trades yet
                "portfolio_value_time_series": []  # No history yet
            }
            write_account(name, fields)  # Save the new account to the database
        return cls(**fields)
        # cls(**fields) is like saying Account(name="mo", balance=10000, ...)
        # The ** unpacks the dictionary into keyword arguments.

    def save(self):
        """Save the current state of this account to the database."""
        write_account(self.name.lower(), self.model_dump())
        # model_dump() converts the Pydantic object back into a plain dictionary
        # so it can be saved as JSON in the database.

    def reset(self, strategy: str):
        """Wipe the account clean and start fresh with a new strategy."""
        self.balance = INITIAL_BALANCE
        self.strategy = strategy
        self.holdings = {}
        self.transactions = []
        self.portfolio_value_time_series = []
        self.save()

    def deposit(self, amount: float):
        """Add cash to the account (like depositing money at a bank)."""
        if amount <= 0:
            raise ValueError("Deposit amount must be positive.")
            # raise ValueError stops the program and shows an error message
        self.balance += amount  # += means "add to the existing value"
        print(f"Deposited ${amount}. New balance: ${self.balance}")
        self.save()

    def withdraw(self, amount: float):
        """Remove cash from the account (like withdrawing from an ATM)."""
        if amount > self.balance:
            raise ValueError("Insufficient funds for withdrawal.")
        self.balance -= amount  # -= means "subtract from the existing value"
        print(f"Withdrew ${amount}. New balance: ${self.balance}")
        self.save()

    def buy_shares(self, symbol: str, quantity: int, rationale: str) -> str:
        """
        Buy shares of a stock.
        
        Steps:
        1. Look up the current stock price
        2. Add the spread (you pay a tiny bit more than market price)
        3. Check you have enough cash
        4. Add the shares to your holdings
        5. Record the transaction
        6. Deduct the cost from your balance
        7. Save everything to the database
        
        Returns: A text report of the account after the purchase
        """
        price = get_share_price(symbol)         # Step 1: Get current price (e.g., $180)
        buy_price = price * (1 + SPREAD)        # Step 2: Add spread (e.g., $180.36)
        total_cost = buy_price * quantity       # Total cash needed (e.g., 3 × $180.36 = $541.08)

        if total_cost > self.balance:
            raise ValueError("Insufficient funds to buy shares.")
        elif price == 0:
            raise ValueError(f"Unrecognized symbol {symbol}")
            # price=0 means the stock ticker wasn't found

        # Step 4: Update holdings
        # .get(symbol, 0) means "get current shares of this stock, or 0 if we don't own any"
        self.holdings[symbol] = self.holdings.get(symbol, 0) + quantity
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # strftime formats the date as a string: "2025-06-08 14:30:00"

        # Step 5: Create a Transaction record (like a receipt)
        transaction = Transaction(
            symbol=symbol, quantity=quantity, price=buy_price,
            timestamp=timestamp, rationale=rationale
        )
        self.transactions.append(transaction)  # append = add to end of list

        # Step 6: Deduct cost from cash
        self.balance -= total_cost
        self.save()                                                    # Step 7: Save to DB
        write_log(self.name, "account", f"Bought {quantity} of {symbol}")  # Audit trail
        return "Completed. Latest details:\n" + self.report()

    def sell_shares(self, symbol: str, quantity: int, rationale: str) -> str:
        """
        Sell shares of a stock.
        
        Similar to buy_shares but in reverse:
        - You get slightly LESS than market price (spread)
        - Shares are removed from holdings
        - Cash is added to balance
        """
        if self.holdings.get(symbol, 0) < quantity:
            raise ValueError(f"Cannot sell {quantity} shares of {symbol}. Not enough shares held.")

        price = get_share_price(symbol)           # Current market price
        sell_price = price * (1 - SPREAD)         # You get slightly less (spread)
        total_proceeds = sell_price * quantity    # Cash you'll receive

        # Remove shares from holdings
        self.holdings[symbol] -= quantity
        if self.holdings[symbol] == 0:
            del self.holdings[symbol]  # Remove the key entirely if no shares left
            # del = delete a key from a dictionary

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # quantity is NEGATIVE for sells — this makes it clear in the transaction history
        transaction = Transaction(
            symbol=symbol, quantity=-quantity, price=sell_price,
            timestamp=timestamp, rationale=rationale
        )
        self.transactions.append(transaction)

        # Add sale proceeds to cash balance
        self.balance += total_proceeds
        self.save()
        write_log(self.name, "account", f"Sold {quantity} of {symbol}")
        return "Completed. Latest details:\n" + self.report()

    def calculate_portfolio_value(self):
        """
        Calculate what your entire account is worth right now.
        Formula: cash balance + (current price × quantity) for each stock you own.
        """
        total_value = self.balance  # Start with cash
        for symbol, quantity in self.holdings.items():
            # .items() iterates over each stock and its quantity
            total_value += get_share_price(symbol) * quantity
        return total_value

    def calculate_profit_loss(self, portfolio_value: float):
        """
        Calculate how much money you've made or lost from trading.
        
        Formula: portfolio_value - (total money spent on trades) - cash_balance
        A positive number means you're making money, negative means losing.
        """
        initial_spend = sum(transaction.total() for transaction in self.transactions)
        # sum() adds up all the transaction totals
        return portfolio_value - initial_spend - self.balance

    def get_holdings(self):
        """Return the dictionary of stocks you currently own."""
        return self.holdings

    def get_profit_loss(self):
        """Convenience method to get current P&L."""
        return self.calculate_profit_loss()

    def list_transactions(self):
        """
        Return all transactions as a list of dictionaries.
        model_dump() converts each Pydantic Transaction object into a plain dict.
        """
        return [transaction.model_dump() for transaction in self.transactions]
        # This is a "list comprehension" — a compact way to transform every item in a list

    def report(self) -> str:
        """
        Generate a complete JSON report of the account.
        
        Includes everything: balance, holdings, transactions,
        plus calculated fields: total_portfolio_value and total_profit_loss.
        Also records this moment in the time series for historical tracking.
        """
        portfolio_value = self.calculate_portfolio_value()
        # Add this data point to the historical time series
        self.portfolio_value_time_series.append(
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), portfolio_value)
        )
        self.save()
        pnl = self.calculate_profit_loss(portfolio_value)
        data = self.model_dump()                    # Convert entire account to dict
        data["total_portfolio_value"] = portfolio_value  # Add calculated field
        data["total_profit_loss"] = pnl                  # Add calculated field
        write_log(self.name, "account", f"Retrieved account details")
        return json.dumps(data)  # Convert dict to JSON string

    def get_strategy(self) -> str:
        """Return the current investment strategy text."""
        write_log(self.name, "account", f"Retrieved strategy")
        return self.strategy

    def change_strategy(self, strategy: str) -> str:
        """
        Update the investment strategy.
        The AI agent calls this when it decides to change its approach.
        """
        self.strategy = strategy
        self.save()
        write_log(self.name, "account", f"Changed strategy")
        return "Changed strategy"
