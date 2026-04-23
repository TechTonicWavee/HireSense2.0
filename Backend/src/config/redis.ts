class MockRedis {
  private data: Record<string, { value: string; expiry: number | null }> = {};
  
  async get(key: string) {
    const item = this.data[key];
    if (!item) return null;
    if (item.expiry && Date.now() > item.expiry) {
      delete this.data[key];
      return null;
    }
    return item.value;
  }
  
  async setex(key: string, seconds: number, value: string) {
    this.data[key] = { value, expiry: Date.now() + seconds * 1000 };
    return "OK";
  }
  
  on(event: string, callback: (...args: any[]) => void) {
    if (event === "connect") setTimeout(callback, 10);
  }
}

export const redis = new MockRedis() as any;
