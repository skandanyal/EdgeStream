#include "../include/database.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <syncstream>

namespace {

constexpr size_t kBatchSize = 30;

int telemetry_callback(void * /*data*/, int argc, char **argv, char **column_name) {
    long long min_ts = 0, max_ts = 0;
    int max_q = 0, dropped = 0;
    double avg_q = 0.0, max_fps = 0.0, avg_fps = 0.0;
    bool is_aggregate_summary = false;

    for (int i = 0; i < argc; ++i) {
        if (!column_name[i] || !argv[i]) continue;
        std::string col = column_name[i];
        std::string val = argv[i];

        try {
            if (col == "min_time_stamp_ms") { min_ts = std::stoll(val); is_aggregate_summary = true; }
            else if (col == "max_time_stamp_ms") { max_ts = std::stoll(val); is_aggregate_summary = true; }
            else if (col == "max_queue_size") { max_q = std::stoi(val); is_aggregate_summary = true; }
            else if (col == "avg_queue_size") { avg_q = std::stod(val); is_aggregate_summary = true; }
            else if (col == "max_fps") { max_fps = std::stod(val); is_aggregate_summary = true; }
            else if (col == "avg_fps") { avg_fps = std::stod(val); is_aggregate_summary = true; }
            else if (col == "total_dropped_frames") { dropped = std::stoi(val); is_aggregate_summary = true; }
            else {
                std::cout << "  " << col << ": " << val << "\n";
            }
        } catch (...) {
            std::cout << "  " << col << ": " << val << "\n";
        }
    }

    if (is_aggregate_summary) {
        double elapsed_sec = (max_ts >= min_ts && min_ts > 0) ? (max_ts - min_ts) / 1000.0 : 0.0;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  Elapsed Time:        " << elapsed_sec << " s\n";
        std::cout << "  Average Throughput:  " << avg_fps << " FPS\n";
        std::cout << "  Peak Throughput:     " << max_fps << " FPS\n";
        std::cout << "  Average Queue Depth: " << avg_q << " frames\n";
        std::cout << "  Max Queue Depth:     " << max_q << " frames\n";
        std::cout << "  Total Dropped:       " << dropped << " frames\n";
    }

    return 0;
}

} // namespace

Database::Database(const std::string &db_name) : db_name_(db_name) {
    int rc = sqlite3_open(db_name_.c_str(), &db);
    if (rc != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Failed to open database '" << db_name_ << "': "
                                    << (db ? sqlite3_errmsg(db) : "out of memory") << "\n";
        if (db) {
            sqlite3_close(db);
            db = nullptr;
        }
        return;
    }

    configure_pragmas();
    if (create_table() == 0) {
        prepare_statements();
    }
    writer_thread_ = std::thread(&Database::writer_loop, this);
}

void Database::configure_pragmas() {
    if (!db) return;
    char *err_msg = nullptr;
    if (sqlite3_exec(db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;", nullptr, nullptr, &err_msg) != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[WARN] Database pragma warning: " << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
    }
}

int Database::create_table() {
    if (!db) return 1;
    const char *sql =
        "CREATE TABLE IF NOT EXISTS telemetry ("
        "ID INTEGER PRIMARY KEY AUTOINCREMENT,"
        "FRAME_NO INTEGER NOT NULL,"
        "TIME_STAMP_MS INTEGER NOT NULL,"
        "QUEUE_SIZE INTEGER NOT NULL,"
        "FPS REAL,"
        "DROPPED_FRAMES INTEGER NOT NULL DEFAULT 0);";

    char *err_msg = nullptr;
    int rc = sqlite3_exec(db, sql, nullptr, nullptr, &err_msg);
    if (rc != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (create_table): " << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

void Database::prepare_statements() {
    if (!db) return;
    const char *insert_sql =
        "INSERT INTO telemetry (FRAME_NO, TIME_STAMP_MS, QUEUE_SIZE, FPS, DROPPED_FRAMES) "
        "VALUES (?1, ?2, ?3, ?4, ?5);";

    if (sqlite3_prepare_v2(db, insert_sql, -1, &insert_stmt_, nullptr) != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (prepare_statements): "
                                    << sqlite3_errmsg(db) << "\n";
        insert_stmt_ = nullptr;
    }
}

void Database::write_batch(std::deque<TelemetryRecord> &batch) {
    if (!db || !insert_stmt_ || batch.empty()) return;

    char *err_msg = nullptr;
    if (sqlite3_exec(db, "BEGIN IMMEDIATE TRANSACTION;", nullptr, nullptr, &err_msg) != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (begin transaction): "
                                    << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
        return;
    }

    for (const auto &rec : batch) {
        sqlite3_reset(insert_stmt_);
        sqlite3_clear_bindings(insert_stmt_);
        sqlite3_bind_int(insert_stmt_, 1, rec.frame_no);
        sqlite3_bind_int64(insert_stmt_, 2, rec.timestamp_ms);
        sqlite3_bind_int(insert_stmt_, 3, rec.queue_size);
        sqlite3_bind_double(insert_stmt_, 4, static_cast<double>(rec.fps));
        sqlite3_bind_int(insert_stmt_, 5, rec.dropped_frames);

        if (sqlite3_step(insert_stmt_) != SQLITE_DONE) {
            std::osyncstream(std::cerr) << "[ERROR] Database error (step insert): "
                                        << sqlite3_errmsg(db) << "\n";
        }
    }

    if (sqlite3_exec(db, "COMMIT;", nullptr, nullptr, &err_msg) != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (commit): "
                                    << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
    }
}

void Database::writer_loop() {
    while (true) {
        std::deque<TelemetryRecord> batch;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] {
                return !queue_.empty() || stop_requested_;
            });

            if (queue_.empty() && stop_requested_) {
                flushing_active_ = false;
                flush_cv_.notify_all();
                break;
            }

            flushing_active_ = true;
            while (!queue_.empty() && batch.size() < kBatchSize) {
                batch.push_back(queue_.front());
                queue_.pop_front();
            }
        }

        write_batch(batch);

        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            flushing_active_ = false;
            if (queue_.empty()) {
                flush_cv_.notify_all();
            }
        }
    }
}

int Database::log_frame(int frame_no, int queue_size, float fps, int dropped_frames) {
    auto timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    return insert_telemetry(frame_no, timestamp_ms, queue_size, fps, dropped_frames);
}

int Database::insert_telemetry(int frame_no, long long timestamp_ms, int queue_size, float fps, int dropped_frames) {
    if (!db || !insert_stmt_) return 1;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stop_requested_) return 1;
        queue_.push_back(TelemetryRecord{frame_no, timestamp_ms, queue_size, fps, dropped_frames});
    }
    queue_cv_.notify_one();
    return 0;
}

void Database::flush() {
    if (!writer_thread_.joinable()) return;
    std::unique_lock<std::mutex> lock(queue_mutex_);
    flush_cv_.wait(lock, [this] {
        return queue_.empty() && !flushing_active_;
    });
}

int Database::display_telemetry() {
    if (!db) return 1;
    flush();

    const char *sql = "SELECT * FROM telemetry;";
    char *err_msg = nullptr;
    int rc = sqlite3_exec(db, sql, telemetry_callback, nullptr, &err_msg);
    if (rc != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (display_telemetry): "
                                    << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

int Database::display_telemetry_metrics() {
    if (!db) return 1;
    flush();

    const char *sql =
        "SELECT "
        "MIN(TIME_STAMP_MS) AS min_time_stamp_ms, "
        "MAX(TIME_STAMP_MS) AS max_time_stamp_ms, "
        "MAX(QUEUE_SIZE) AS max_queue_size, "
        "AVG(QUEUE_SIZE) AS avg_queue_size, "
        "MAX(FPS) AS max_fps, "
        "AVG(FPS) AS avg_fps, "
        "MAX(DROPPED_FRAMES) AS total_dropped_frames "
        "FROM telemetry";
    char *err_msg = nullptr;
    int rc = sqlite3_exec(db, sql, telemetry_callback, nullptr, &err_msg);
    if (rc != SQLITE_OK) {
        std::osyncstream(std::cerr) << "[ERROR] Database error (display_telemetry_metrics): "
                                    << (err_msg ? err_msg : "") << "\n";
        sqlite3_free(err_msg);
        return 1;
    }
    return 0;
}

Database::~Database() {
    if (writer_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            stop_requested_ = true;
        }
        queue_cv_.notify_all();
        writer_thread_.join();
    }
    if (insert_stmt_) {
        sqlite3_finalize(insert_stmt_);
        insert_stmt_ = nullptr;
    }
    if (db) {
        sqlite3_close(db);
        db = nullptr;
    }
}



