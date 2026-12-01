import psycopg2


class DatabaseUtil:
    def __init__(self, db_config):
        self.db_config = db_config
        try:
            self.conn = psycopg2.connect(**db_config)
            self.conn.autocommit = False
            self.cursor = self.conn.cursor()
        except psycopg2.Error as e:
            print(f"Error connecting to the database: {e}")
            raise
        except Exception as e:
            print(f"Unexpected error: {e}")
            raise

    def close(self):
        if self.cursor:
            self.cursor.close()
        if self.conn:
            self.conn.close()

    def schema_details(self, schema_name):
        schema_info_context = ""
        connection = self.conn
        cursor = connection.cursor()

        schema_info_context = f"DatabaseSchema: {schema_name}\n"
        try:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s;",
                (schema_name,),
            )
            tables = cursor.fetchall()
            for table in tables:
                schema_info_context += f"\nTable: {table[0]}\n"
                cursor.execute(
                    "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = %s AND table_name = %s;",
                    (schema_name, table[0]),
                )
                columns = cursor.fetchall()
                for column in columns:
                    schema_info_context += (
                        f"  Column: {column[0]}, Data Type: {column[1]}\n"
                    )

                # adding sample data
                cursor.execute(f"SELECT * FROM {schema_name}.{table[0]} LIMIT 5;")
                sample_data = cursor.fetchall()
                for row in sample_data:
                    schema_info_context += f"  Sample Data: {row}\n"
        except psycopg2.Error as e:
            print(f"Error fetching schema details: {e}")
            raise
        finally:
            cursor.close()
            connection.close()

        return schema_info_context

    def execute_sql(self, query):
        try:
            connection = self.conn
            cursor = connection.cursor()
            cursor.execute(query)
            result = cursor.fetchall()
            connection.commit()
            return str(result)
        except psycopg2.Error as e:
            connection.rollback()
            print(f"Error executing SQL query: {e}")
            raise
        finally:
            cursor.close()
            connection.close()
