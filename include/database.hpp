#ifndef DATABASE_HPP
#define DATABASE_HPP

#include <condition_variable>
#include <deque>
#include <mutex>
#include <sqlite3.h>
#include <string>
#include <thread>

struct TelemetryRecord {
    int frame_no{0};
    long long timestamp_ms{0};
    int queue_size{0};
    float fps{0.0f};
    int dropped_frames{0};
};

class Database {
private:
    sqlite3 *db = nullptr;
    sqlite3_stmt *insert_stmt_ = nullptr;
    std::string db_name_;

    std::deque<TelemetryRecord> queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::condition_variable flush_cv_;
    bool stop_requested_{false};
    bool flushing_active_{false};
    std::thread writer_thread_;

    int create_table();
    void configure_pragmas();
    void prepare_statements();
    void writer_loop();
    void write_batch(std::deque<TelemetryRecord> &batch);

public:
    explicit Database(const std::string &db_name = "database/EdgeStream_data.db");
    ~Database();

    Database(const Database &) = delete;
    Database &operator=(const Database &) = delete;
    Database(Database &&) = delete;
    Database &operator=(Database &&) = delete;

    // Enqueues telemetry asynchronously (non-blocking for the consumer thread)
    int log_frame(int frame_no, int queue_size, float fps, int dropped_frames = 0);

    int insert_telemetry(int frame_no, long long timestamp_ms, int queue_size,
                         float fps, int dropped_frames = 0);

    // Blocks until all queued telemetry records are committed to SQLite
    void flush();

    int display_telemetry();

    int display_telemetry_metrics();
};

#endif